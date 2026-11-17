#!/usr/bin/env python
"""stMIMS model trainer."""

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cluster import KMeans
from tqdm import tqdm


class StMIMSTrainer:

    def __init__(
        self,
        processed_data: np.ndarray,
        graph_dict: dict,
        model: nn.Module,
        pre_epochs: int = 200,
        epochs: int = 200,
        corrupt: float = 0.001,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        kl_weight: float = 100,
        mse_weight: float = 10,
        bce_kld_weight: float = 0.1,
        use_gpu: bool = True,
    ):
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.processed_data = processed_data
        self.data = torch.FloatTensor(processed_data).to(self.device)
        self.adj_label = graph_dict["adj_label"].float().to(self.device)
        self.adj = self.to_edge_index(graph_dict).to(self.device)
        self.norm = graph_dict["norm_value"]
        self.num_spots = self.data.shape[0]

        self.model = model.to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        self.pre_epochs = pre_epochs
        self.epochs = epochs
        self.corrupt = corrupt
        self.kl_weight = kl_weight
        self.mse_weight = mse_weight
        self.bce_kld_weight = bce_kld_weight
        self.dec_tol = 0
        self.q_stride = 20

    def to_edge_index(self, graph_dict: dict) -> torch.Tensor:
        adj_norm = graph_dict["adj_norm"]
        if isinstance(adj_norm, torch.Tensor):
            if adj_norm.layout == torch.sparse_coo:
                return adj_norm.coalesce().indices().long()
            if adj_norm.ndim == 2 and adj_norm.shape[0] == 2:
                return adj_norm.long()
            if adj_norm.ndim == 2:
                return (adj_norm > 0).nonzero(as_tuple=False).t().long()

        if hasattr(adj_norm, "coo"):
            row, col, _ = adj_norm.coo()
            return torch.stack([row.long(), col.long()], dim=0)

        if hasattr(adj_norm, "to_dense"):
            dense = adj_norm.to_dense()
            return (dense > 0).nonzero(as_tuple=False).t().long()

        adj_label = graph_dict["adj_label"]
        return (adj_label > 0).nonzero(as_tuple=False).t().long()

    def forward_model(self, inputs: torch.Tensor):
        """Run a forward pass."""

        z, mu, logvar, de_feat, out_q, _, _ = self.model(inputs, self.adj)
        preds = self.model.dc(z)
        return z, mu, logvar, de_feat, out_q, preds

    def compute_stmims_loss(
        self,
        de_feat: torch.Tensor,
        preds: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the training loss."""

        return self.model.stmims_loss(
            decoded=de_feat,
            x=self.data,
            preds=preds,
            labels=self.adj_label,
            mu=mu,
            logvar=logvar,
            n_nodes=self.num_spots,
            norm=self.norm,
            mask=self.adj_label,
            mse_weight=self.mse_weight,
            bce_kld_weight=self.bce_kld_weight,
        )

    def pretrain(self, grad_clip: float = 5.0) -> None:
        with tqdm(
            total=self.pre_epochs,
            desc="Pretraining initial model",
            ncols=80,
            dynamic_ncols=True,
            leave=True,
        ) as pbar:
            for _ in range(self.pre_epochs):
                inputs_corr = self.masking_noise(self.data, self.corrupt)
                self.model.train()
                self.optimizer.zero_grad()

                _, mu, logvar, de_feat, _, preds = self.forward_model(inputs_corr)
                loss = self.compute_stmims_loss(de_feat, preds, mu, logvar)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()
                pbar.update(1)

    @torch.no_grad()
    def process(self):
        self.model.eval()
        z, _, _, _, out_q, _ = self.forward_model(self.data)
        return z.cpu().numpy(), out_q.cpu().numpy()

    def fit(
        self,
        cluster_n: int = 20,
        cluster_type: str = "Leiden",
        resolution: float = 1.0,
        pretrain: bool = True,
    ):
        if pretrain:
            self.pretrain()
            pre_z, _ = self.process()
        else:
            pre_z, _ = self.process()

        y_pred_last = self.initialize_clusters(pre_z, cluster_n, cluster_type, resolution)

        with tqdm(
            total=self.epochs,
            desc="Training final model",
            ncols=80,
            dynamic_ncols=True,
            leave=True,
        ) as pbar:
            for epoch in range(self.epochs):
                if epoch % self.q_stride == 0:
                    _, q_np = self.process()
                    q = self.model.target_distribution(torch.Tensor(q_np).to(self.device))
                    y_pred = q.cpu().numpy().argmax(1)
                    delta_label = np.sum(y_pred != y_pred_last) / y_pred.shape[0]
                    y_pred_last = y_pred.copy()
                    if epoch > 0 and delta_label < self.dec_tol:
                        break
                self.train_step(q)
                pbar.update(1)

        _, q = self.process()
        return q.argmax(1)

    def train_step(self, q: torch.Tensor) -> None:
        self.model.train()
        self.optimizer.zero_grad()

        _, mu, logvar, de_feat, out_q, preds = self.forward_model(self.data)
        loss_stmims = self.compute_stmims_loss(de_feat, preds, mu, logvar)
        loss_kl = F.kl_div(out_q.log(), q, reduction="batchmean")
        loss = self.kl_weight * loss_kl + loss_stmims

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()

    def initialize_clusters(self, z: np.ndarray, cluster_n: int, cluster_type: str, resolution: float):
        cluster_type_normalized = cluster_type.lower()
        if cluster_type_normalized == "kmeans":
            kmeans = KMeans(n_clusters=cluster_n, n_init=cluster_n * 2, random_state=88)
            y_pred = kmeans.fit_predict(z)
            centers = kmeans.cluster_centers_
        elif cluster_type_normalized in {"leiden", "louvain"}:
            cluster_data = sc.AnnData(z)
            sc.pp.neighbors(cluster_data, n_neighbors=cluster_n)
            if cluster_type_normalized == "leiden":
                sc.tl.leiden(
                    cluster_data,
                    resolution=resolution,
                    key_added="leiden",
                    flavor="igraph",
                    n_iterations=2,
                    directed=False,
                )
                label_key = "leiden"
            else:
                sc.tl.louvain(cluster_data, resolution=resolution, key_added="louvain")
                label_key = "louvain"
            y_pred = cluster_data.obs[label_key].astype(int).to_numpy()
            features = pd.DataFrame(z, index=np.arange(z.shape[0]))
            groups = pd.Series(y_pred, index=np.arange(z.shape[0]), name="Group")
            centers = np.asarray(pd.concat([features, groups], axis=1).groupby("Group").mean())
        else:
            raise ValueError("cluster_type must be one of: KMeans, Leiden, Louvain")

        self.model.cluster_layer.data = torch.tensor(centers, device=self.device, dtype=torch.float32)
        return y_pred

    @staticmethod
    def masking_noise(data: torch.Tensor, frac: float) -> torch.Tensor:
        data_noise = data.clone()
        mask = torch.rand(data.size(), device=data.device) < frac
        data_noise[mask] = 0
        return data_noise
