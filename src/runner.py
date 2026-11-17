#!/usr/bin/env python3
"""stMIMS experiment runner."""

import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import psutil
import scanpy as sc
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .adj import graph
from .augment import augment_adata
from .model import StMIMSModel
from .trainer import StMIMSTrainer
from .utils import (
    read_10X_Visium,
    read_SlideSeq,
    read_merfish,
    read_stereoSeq,
    refine,
)


class StMIMSRunner:
    """Load data, train the model, and identify spatial domains."""

    def __init__(
        self,
        save_path: str = "./",
        task: str = "Identify_Domain",
        pre_epochs: int = 1000,
        epochs: int = 500,
        use_gpu: bool = True,
    ):
        self.save_path = Path(save_path)
        self.task = task
        self.pre_epochs = pre_epochs
        self.epochs = epochs
        self.use_gpu = use_gpu

    def resolve_reader(self, platform: str):
        platform_options = ["Visium", "MERFISH", "slideSeq", "stereoSeq"]
        if platform not in platform_options:
            raise ValueError(f"Platform must be one of {platform_options}")

        reader_map = {
            "Visium": read_10X_Visium,
            "MERFISH": read_merfish,
            "slideSeq": read_SlideSeq,
            "stereoSeq": read_stereoSeq,
        }
        return reader_map[platform]

    def save_raw_adata(self, adata: sc.AnnData, data_name: str) -> None:
        """Save the raw H5AD file in the standard output directory."""

        save_dir = self.save_path / "Data" / data_name
        save_dir.mkdir(parents=True, exist_ok=True)
        adata.write(save_dir / f"{data_name}_raw.h5ad", compression="gzip")

    @staticmethod
    def ensure_neighbors(adata: sc.AnnData, use_obsm: str) -> None:
        """Build the neighbor graph if it is missing."""

        if use_obsm not in adata.obsm:
            raise KeyError(f"{use_obsm} not found in adata.obsm")
        if "neighbors" not in adata.uns:
            sc.pp.neighbors(adata, use_rep=use_obsm)

    @staticmethod
    def score_cluster_quality(embedding: np.ndarray, labels) -> Optional[dict]:
        labels = pd.Series(labels).astype(str)
        label_array = labels.to_numpy()
        n_clusters = labels.nunique()
        n_obs = labels.shape[0]
        if n_clusters < 2 or n_clusters >= n_obs:
            return None

        scores = {
            "silhouette": -np.inf,
            "calinski_harabasz": -np.inf,
            "davies_bouldin": np.inf,
        }
        try:
            scores["silhouette"] = float(
                silhouette_score(
                    embedding,
                    label_array,
                    sample_size=min(2000, n_obs),
                    random_state=0,
                )
            )
        except ValueError:
            pass
        try:
            scores["calinski_harabasz"] = float(
                calinski_harabasz_score(embedding, label_array)
            )
        except ValueError:
            pass
        try:
            scores["davies_bouldin"] = float(davies_bouldin_score(embedding, label_array))
        except ValueError:
            pass

        scores["rank_key"] = (
            scores["silhouette"],
            scores["calinski_harabasz"],
            -scores["davies_bouldin"],
        )
        return scores

    def collect_resolution_candidates(
        self,
        adata: sc.AnnData,
        resolution_range,
        use_obsm: str,
        key_added: str = "_tmp_leiden_resolution",
    ) -> List[dict]:
        embedding = np.asarray(adata.obsm[use_obsm])
        candidates = []

        for resolution in resolution_range:
            sc.tl.leiden(
                adata,
                random_state=0,
                resolution=float(resolution),
                key_added=key_added,
                flavor="igraph",
                n_iterations=2,
                directed=False,
            )
            labels = adata.obs[key_added].astype(str)
            quality = self.score_cluster_quality(embedding, labels)
            if quality is None:
                continue
            candidates.append(
                {
                    "resolution": float(resolution),
                    "n_clusters": int(labels.nunique()),
                    "quality": quality,
                }
            )

        if key_added in adata.obs:
            del adata.obs[key_added]

        return candidates

    @staticmethod
    def describe_resolution_candidate(candidate: dict) -> str:
        quality = candidate["quality"]
        return (
            f"resolution={candidate['resolution']:.2f}, "
            f"clusters={candidate['n_clusters']}, "
            f"silhouette={quality['silhouette']:.4f}, "
            f"CH={quality['calinski_harabasz']:.2f}, "
            f"DB={quality['davies_bouldin']:.4f}"
        )

    @staticmethod
    def refine_predictions(
        sample_ids,
        pred_labels,
        spatial_coords: np.ndarray,
        shape: str,
    ):
        """Refine labels using spatial neighborhood voting."""

        distance_matrix = cdist(spatial_coords, spatial_coords, metric="euclidean")
        return refine(
            sample_id=sample_ids,
            pred=pred_labels,
            dis=distance_matrix,
            shape=shape,
        )

    def load_adata(
        self,
        platform: str,
        data_path: str,
        data_name: str,
        verbose: bool = True,
    ) -> sc.AnnData:
        """Load spatial transcriptomics data."""

        reader = self.resolve_reader(platform)
        adata = reader(os.path.join(data_path, data_name))

        if verbose:
            self.save_raw_adata(adata, data_name)
        return adata

    def augment_data(
        self,
        adata: sc.AnnData,
        adjacent_weight: float = 0.3,
        neighbour_k: int = 4,
        spatial_k: int = 30,
        n_components: int = 100,
        md_dist_type: str = "cosine",
        gb_dist_type: str = "correlation",
        use_morphological: bool = True,
        use_data: str = "raw",
        spatial_type: str = "KDTree",
    ) -> sc.AnnData:
        """Augment the expression matrix used for training."""

        adata = augment_adata(
            adata,
            md_dist_type=md_dist_type,
            gb_dist_type=gb_dist_type,
            n_components=n_components,
            use_morphological=use_morphological,
            use_data=use_data,
            neighbour_k=neighbour_k,
            adjacent_weight=adjacent_weight,
            spatial_k=spatial_k,
            spatial_type=spatial_type,
        )
        print("Step 1: Data augmentation completed")
        return adata

    def build_spatial_graph(
        self,
        spatial_coords: np.ndarray,
        distType: str = "BallTree",
        k: int = 16,
        rad_cutoff: float = 150,
    ) -> dict:
        """Build the spatial graph."""

        graph_dict = graph(
            spatial_coords,
            distType=distType,
            k=k,
            rad_cutoff=rad_cutoff,
        ).main()
        print("Step 2: Spatial graph computation completed")
        return graph_dict

    def select_cluster_resolution(
        self,
        adata: sc.AnnData,
        resolution_range: Optional[List[float]] = None,
        use_obsm: str = "stMIMS_embed",
    ) -> float:
        """Search for a clustering resolution using the Calinski-Harabasz score."""

        if resolution_range is None:
            resolution_range = list(np.arange(0.1, 2.5, 0.01))

        self.ensure_neighbors(adata, use_obsm)

        candidates = self.collect_resolution_candidates(
            adata,
            resolution_range=resolution_range,
            use_obsm=use_obsm,
        )
        if not candidates:
            print("Warning: no valid resolution candidate found, fallback to 1.0")
            return 1.0

        best_candidate = max(candidates, key=lambda item: item["quality"]["rank_key"])
        print(f"Optimal resolution: {self.describe_resolution_candidate(best_candidate)}")
        return best_candidate["resolution"]

    def match_domain_count_resolution(
        self,
        adata: sc.AnnData,
        n_domains: int,
        use_obsm: str = "stMIMS_embed",
    ) -> float:
        """Find a Leiden resolution that yields the target number of domains."""

        self.ensure_neighbors(adata, use_obsm)

        candidates = self.collect_resolution_candidates(
            adata,
            resolution_range=np.arange(0.1, 2.5, 0.01),
            use_obsm=use_obsm,
        )
        exact_candidates = [
            candidate for candidate in candidates if candidate["n_clusters"] == n_domains
        ]
        if exact_candidates:
            best_candidate = max(
                exact_candidates,
                key=lambda item: item["quality"]["rank_key"],
            )
            print(
                f"Selected Leiden resolution from {len(exact_candidates)} exact "
                f"{n_domains}-domain candidates: "
                f"{self.describe_resolution_candidate(best_candidate)}"
            )
            return best_candidate["resolution"]

        if candidates:
            min_gap = min(abs(candidate["n_clusters"] - n_domains) for candidate in candidates)
            nearest_candidates = [
                candidate
                for candidate in candidates
                if abs(candidate["n_clusters"] - n_domains) == min_gap
            ]
            best_candidate = max(
                nearest_candidates,
                key=lambda item: item["quality"]["rank_key"],
            )
            print(
                f"Warning: no exact {n_domains}-domain resolution found; "
                f"selected closest candidate: "
                f"{self.describe_resolution_candidate(best_candidate)}"
            )
            return best_candidate["resolution"]

        print("Warning: no valid resolution candidate found, fallback to 1.0")
        return 1.0

    def prepare_training_data(self, adata: sc.AnnData, pca_n_comps: int = 200) -> np.ndarray:
        """Convert the augmented expression matrix to model inputs."""

        adata.raw = adata
        adata.X = adata.obsm["augment_gene_data"].astype(np.float64)
        data = sc.pp.normalize_total(adata, target_sum=1, inplace=False)["X"]
        data = sc.pp.log1p(data)
        data = sc.pp.scale(data)
        data = sc.pp.pca(data, n_comps=pca_n_comps)
        return data

    def build_model(
        self,
        data: np.ndarray,
        conv_type: str,
        linear_encoder_hidden: List[int],
        linear_decoder_hidden: List[int],
        conv_hidden: List[int],
        p_drop: float,
        dec_cluster_n: int,
        transformer_heads: int,
        transformer_beta: bool,
    ) -> StMIMSModel:
        """Build the stMIMS model."""

        return StMIMSModel(
            input_dim=data.shape[1],
            Conv_type=conv_type,
            linear_encoder_hidden=linear_encoder_hidden,
            linear_decoder_hidden=linear_decoder_hidden,
            conv_hidden=conv_hidden,
            p_drop=p_drop,
            dec_cluster_n=dec_cluster_n,
            transformer_heads=transformer_heads,
            transformer_beta=transformer_beta,
        )

    def create_trainer(
        self,
        data: np.ndarray,
        graph_dict: dict,
        model: StMIMSModel,
        kl_weight: float,
        mse_weight: float,
        bce_kld_weight: float,
    ):
        """Create the spatial domain trainer."""

        if self.task != "Identify_Domain":
            raise ValueError(f"Unknown task type: {self.task}")

        return StMIMSTrainer(
            data,
            graph_dict,
            model,
            pre_epochs=self.pre_epochs,
            epochs=self.epochs,
            kl_weight=kl_weight,
            mse_weight=mse_weight,
            bce_kld_weight=bce_kld_weight,
            use_gpu=self.use_gpu,
        )

    def fit_embedding_model(
        self,
        data: np.ndarray,
        graph_dict: dict,
        conv_type: str = "TransformerConv",
        linear_encoder_hidden: List[int] = [64, 32],
        linear_decoder_hidden: List[int] = [64],
        conv_hidden: List[int] = [64, 32],
        p_drop: float = 0.1,
        dec_cluster_n: int = 20,
        kl_weight: float = 1.0,
        mse_weight: float = 1.0,
        bce_kld_weight: float = 1.0,
        transformer_heads: int = 4,
        transformer_beta: bool = True,
    ) -> np.ndarray:
        """Train the model and return the embedding."""

        print("Running stMIMS analysis...")
        start_time = time.time()

        model = self.build_model(
            data=data,
            conv_type=conv_type,
            linear_encoder_hidden=linear_encoder_hidden,
            linear_decoder_hidden=linear_decoder_hidden,
            conv_hidden=conv_hidden,
            p_drop=p_drop,
            dec_cluster_n=dec_cluster_n,
            transformer_heads=transformer_heads,
            transformer_beta=transformer_beta,
        )
        trainer = self.create_trainer(
            data=data,
            graph_dict=graph_dict,
            model=model,
            kl_weight=kl_weight,
            mse_weight=mse_weight,
            bce_kld_weight=bce_kld_weight,
        )

        trainer.fit(cluster_type="Leiden")
        embeddings, _ = trainer.process()

        mem_usage = psutil.Process(os.getpid()).memory_info().rss / 1024**3
        total_time = (time.time() - start_time) / 60
        print("Step 3: stMIMS training completed")
        print(f"Memory usage: {mem_usage:.2f} GB")
        print(f"Total time: {total_time:.2f} minutes")
        print("Analysis completed successfully")
        return embeddings

    def cluster_domains(
        self,
        adata: sc.AnnData,
        n_domains: int,
        priori: bool = True,
        use_obsm: str = "stMIMS_embed",
        key_added: str = "stMIMS_domain",
        output_key: str = "stMIMS_refine_domain",
        shape: str = "hexagon",
    ) -> sc.AnnData:
        """Cluster spots and refine labels using spatial neighbors."""

        self.ensure_neighbors(adata, use_obsm)

        if priori:
            resolution = self.match_domain_count_resolution(
                adata,
                n_domains=n_domains,
                use_obsm=use_obsm,
            )
        else:
            resolution = self.select_cluster_resolution(adata, use_obsm=use_obsm)

        sc.tl.leiden(
            adata,
            resolution=resolution,
            key_added=key_added,
            flavor="igraph",
            n_iterations=2,
            directed=False,
        )

        refined = self.refine_predictions(
            sample_ids=adata.obs.index.tolist(),
            pred_labels=adata.obs[key_added].tolist(),
            spatial_coords=adata.obsm["spatial"],
            shape=shape,
        )
        adata.obs[output_key] = pd.Categorical(refined)
        return adata
