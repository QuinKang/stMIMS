#!/usr/bin/env python
"""Core stMIMS model."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch_geometric.nn import BatchNorm, Sequential

def target_distribution(target: torch.Tensor) -> torch.Tensor:
    """Compute the target distribution for the DEC clustering head."""

    weight = (target**2) / torch.sum(target, 0)
    return (weight.t() / torch.sum(weight, 1)).t()


def stmims_loss(
    decoded: torch.Tensor,
    x: torch.Tensor,
    preds: torch.Tensor,
    labels: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    n_nodes: int,
    norm: float,
    mask: Optional[torch.Tensor] = None,
    mse_weight: float = 10,
    bce_kld_weight: float = 0.1,
) -> torch.Tensor:
    """Compute the joint reconstruction and variational graph loss."""

    mse_loss = F.mse_loss(decoded, x)
    if mask is not None:
        preds = preds * mask
        labels = labels * mask
    bce_loss = norm * F.binary_cross_entropy_with_logits(preds, labels)
    kld = -0.5 / n_nodes * torch.mean(
        torch.sum(1 + 2 * logvar - mu.pow(2) - logvar.exp().pow(2), 1)
    )
    return mse_weight * mse_loss + bce_kld_weight * (bce_loss + kld)


class StMIMSModel(nn.Module):
    """stMIMS model backbone."""

    def __init__(
        self,
        input_dim: int,
        Conv_type: str = "TransformerConv",
        linear_encoder_hidden: list = [32, 20],
        linear_decoder_hidden: list = [32],
        conv_hidden: list = [32, 8],
        p_drop: float = 0.01,
        dec_cluster_n: int = 15,
        alpha: float = 0.9,
        activate: str = "relu",
        transformer_heads: int = 4,
        transformer_beta: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.Conv_type = Conv_type
        self.alpha = alpha
        self.conv_hidden = conv_hidden
        self.linear_encoder_hidden = linear_encoder_hidden
        self.linear_decoder_hidden = linear_decoder_hidden
        self.activate = activate
        self.p_drop = p_drop
        self.dec_cluster_n = dec_cluster_n
        self.transformer_heads = transformer_heads
        self.transformer_beta = transformer_beta

        current_dim = self.input_dim
        self.encoder = nn.Sequential()
        for layer_idx, hidden_size in enumerate(linear_encoder_hidden):
            self.encoder.add_module(
                f"encoder_L{layer_idx}",
                self.build_network(current_dim, hidden_size),
            )
            current_dim = hidden_size

        current_dim = linear_encoder_hidden[-1] + conv_hidden[-1]
        self.decoder = nn.Sequential()
        for layer_idx, hidden_size in enumerate(linear_decoder_hidden):
            self.decoder.add_module(
                f"decoder_L{layer_idx}",
                self.build_network(current_dim, hidden_size),
            )
            current_dim = hidden_size
        self.decoder.add_module("decoder_out", nn.Linear(current_dim, self.input_dim))

        self.build_graph_conv_layers()
        self.build_adaptive_graph_fusion()
        self.dc = InnerProductDecoder(p_drop)
        latent_dim = self.linear_encoder_hidden[-1] + self.conv_hidden[-1]
        self.cluster_layer = Parameter(torch.Tensor(self.dec_cluster_n, latent_dim))
        torch.nn.init.xavier_normal_(self.cluster_layer.data)

    def build_network(self, in_features: int, out_features: int) -> nn.Sequential:
        layers = [
            nn.Linear(in_features, out_features),
            BatchNorm(out_features, momentum=0.01, eps=0.001),
        ]
        if self.activate == "relu":
            layers.append(nn.ELU())
        elif self.activate == "sigmoid":
            layers.append(nn.Sigmoid())
        if self.p_drop > 0:
            layers.append(nn.Dropout(self.p_drop))
        return nn.Sequential(*layers)

    def make_conv(self, in_channels: int, out_channels: int):
        from torch_geometric.nn import __dict__ as geom_nn_dict

        conv_kwargs = {
            "TransformerConv": {
                "heads": self.transformer_heads,
                "concat": False,
                "beta": self.transformer_beta,
                "dropout": self.p_drop,
            }
        }.get(self.Conv_type, {})
        return geom_nn_dict[self.Conv_type](in_channels, out_channels, **conv_kwargs)

    def build_adaptive_graph_fusion(self) -> None:
        encoder_dim = self.linear_encoder_hidden[-1]
        graph_dim = self.conv_hidden[-1]
        self.graph_residual = nn.Linear(encoder_dim, graph_dim)
        self.graph_gate = nn.Sequential(
            nn.Linear(encoder_dim + graph_dim, graph_dim),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.graph_residual.weight)
        nn.init.zeros_(self.graph_residual.bias)

    def fuse_branches(self, feat_x: torch.Tensor, gnn_z: torch.Tensor) -> torch.Tensor:
        gate = self.graph_gate(torch.cat((feat_x, gnn_z), dim=1))
        residual = self.graph_residual(feat_x)
        return gnn_z + gate * residual

    def build_graph_conv_layers(self) -> None:
        self.conv = Sequential(
            "x, edge_index",
            [
                (
                    self.make_conv(self.linear_encoder_hidden[-1], self.conv_hidden[0] * 2),
                    "x, edge_index -> x",
                ),
                BatchNorm(self.conv_hidden[0] * 2),
                nn.ReLU(inplace=True),
            ],
        )
        self.conv_mean = Sequential(
            "x, edge_index",
            [(self.make_conv(self.conv_hidden[0] * 2, self.conv_hidden[-1]), "x, edge_index -> x")],
        )
        self.conv_logvar = Sequential(
            "x, edge_index",
            [(self.make_conv(self.conv_hidden[0] * 2, self.conv_hidden[-1]), "x, edge_index -> x")],
        )

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        feat_x = self.encoder(x)
        conv_x = self.conv(feat_x, edge_index)
        return self.conv_mean(conv_x, edge_index), self.conv_logvar(conv_x, edge_index), feat_x

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        return mu

    def target_distribution(self, target: torch.Tensor):
        return target_distribution(target)

    def stmims_loss(
        self,
        decoded: torch.Tensor,
        x: torch.Tensor,
        preds: torch.Tensor,
        labels: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        n_nodes: int,
        norm: float,
        mask: Optional[torch.Tensor] = None,
        mse_weight: float = 10,
        bce_kld_weight: float = 0.1,
    ) -> torch.Tensor:
        return stmims_loss(
            decoded=decoded,
            x=x,
            preds=preds,
            labels=labels,
            mu=mu,
            logvar=logvar,
            n_nodes=n_nodes,
            norm=norm,
            mask=mask,
            mse_weight=mse_weight,
            bce_kld_weight=bce_kld_weight,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        mu, logvar, feat_x = self.encode(x, edge_index)
        gnn_z = self.reparameterize(mu, logvar)
        fused_gnn_z = self.fuse_branches(feat_x, gnn_z)
        z = torch.cat((feat_x, fused_gnn_z), 1)
        de_feat = self.decoder(z)

        q = 1.0 / (
            (1.0 + torch.sum(torch.pow(z.unsqueeze(1) - self.cluster_layer, 2), 2) / self.alpha) + 1e-8
        )
        q = q.pow((self.alpha + 1.0) / 2.0)
        q = (q.t() / torch.sum(q, 1)).t()
        return z, mu, logvar, de_feat, q, feat_x, fused_gnn_z


class InnerProductDecoder(nn.Module):
    """Reconstruct graph connections from latent inner products."""

    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = dropout

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = F.dropout(z, self.dropout, training=self.training)
        return torch.mm(z, z.t())
