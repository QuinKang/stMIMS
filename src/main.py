"""Experiment workflow, evaluation, and output handling."""

import os
from typing import Callable, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix, homogeneity_completeness_v_measure

from .fusion import generate_fused_features
from .image_feature import ImageFeatureExtractor, image_crop
from .runner import StMIMSRunner
from .simclr import ContrastiveLoss, SimCLRFeatureExtractor, SimCLRModel, SimCLRTrainer
from .utils import seed_everything


def create_domain_runner(save_path: str) -> StMIMSRunner:
    return StMIMSRunner(
        save_path=save_path,
        task="Identify_Domain",
        pre_epochs=500,
        epochs=500,
        use_gpu=True,
    )


def load_ground_truth(data_dir: str, sample_id: str):
    """Load reference labels for a Visium sample."""

    gt_path = os.path.join(data_dir, sample_id, "truth.txt")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")

    gt_df = pd.read_csv(gt_path, header=None, sep=r"\s+", dtype=str)
    gt = gt_df.iloc[:, -1].values

    valid_mask = pd.notna(gt)
    gt_valid = np.array([item for item in gt[valid_mask] if str(item).strip() != ""])

    n_domains = len(pd.unique(gt_valid))
    print(f"Loaded ground truth from: {gt_path}")
    print(f"Detected number of ground-truth domains: {n_domains}")
    return gt, valid_mask, n_domains


def evaluate_domains(adata, ground_truth, valid_mask) -> Dict[str, float]:
    """Compare predicted domains with the reference labels."""

    pred = adata.obs["stMIMS_refine_domain"].astype(str).values

    gt_filtered = ground_truth[valid_mask]
    pred_filtered = pred[valid_mask]

    ari = adjusted_rand_score(gt_filtered, pred_filtered)
    nmi = normalized_mutual_info_score(gt_filtered, pred_filtered)
    cm = contingency_matrix(gt_filtered, pred_filtered)
    purity = np.sum(np.max(cm, axis=0)) / np.sum(cm)
    homogeneity, _, _ = homogeneity_completeness_v_measure(gt_filtered, pred_filtered)

    print("\nEvaluation Metrics:")
    print(f"ARI: {ari:.4f}")
    print(f"NMI: {nmi:.4f}")
    print(f"Purity: {purity:.4f}")
    print(f"Homogeneity: {homogeneity:.4f}\n")

    return {
        "ARI": ari,
        "NMI": nmi,
        "Purity": purity,
        "Homogeneity": homogeneity,
    }


def load_sample_adata(save_path: str, data_dir: str, sample_id: str):
    """Create a runner and load the sample as AnnData."""

    runner = create_domain_runner(save_path)
    adata = runner.load_adata(
        platform="Visium",
        data_path=data_dir,
        data_name=sample_id,
    )
    return runner, adata


def attach_image_features(adata, fused_raw: np.ndarray, fused_pca: np.ndarray):
    """Store fused image features in adata.obsm."""

    adata.obsm["image_feat"] = fused_raw
    adata.obsm["image_feat_pca"] = fused_pca
    return adata


def save_embedding(runner, sample_id: str, stmims_embed: np.ndarray) -> str:
    """Save the embedding."""

    embed_np = np.asarray(stmims_embed, dtype=np.float32)
    embed_tensor = torch.from_numpy(embed_np)
    save_path = os.path.join(str(runner.save_path), f"{sample_id}_stmims_embed.pt")

    torch.save(
        {
            "sample_id": sample_id,
            "stmims_embed": embed_tensor,
            "shape": list(embed_np.shape),
            "dtype": str(embed_np.dtype),
        },
        save_path,
    )

    print("\nSaved stMIMS embedding summary:")
    print(f"Path: {save_path}")
    print(f"Shape: {embed_np.shape}")
    print(f"Dtype: {embed_np.dtype}")
    print(f"Min: {embed_np.min():.6f}")
    print(f"Max: {embed_np.max():.6f}")
    print(f"Mean: {embed_np.mean():.6f}")
    print(f"Std: {embed_np.std():.6f}")

    print("\nstMIMS embedding matrix:")
    print(repr(embed_np))

    return save_path


def generate_stmims_embedding(
    runner,
    adata,
    sample_id: str,
    pca_n_comps: int,
    conv_type: str,
    linear_encoder_hidden,
    linear_decoder_hidden,
    conv_hidden,
    transformer_heads: int,
    transformer_beta: bool,
    p_drop: float,
    dec_cluster_n: int,
):
    """Preprocess inputs, build the spatial graph, and train the model."""

    adata = runner.augment_data(
        adata,
        spatial_type="BallTree",
        use_morphological=True,
    )

    graph_dict = runner.build_spatial_graph(
        adata.obsm["spatial"],
        distType="KDTree",
    )

    data = runner.prepare_training_data(
        adata,
        pca_n_comps=pca_n_comps,
    )

    stmims_embed = runner.fit_embedding_model(
        data=data,
        graph_dict=graph_dict,
        conv_type=conv_type,
        linear_encoder_hidden=linear_encoder_hidden,
        linear_decoder_hidden=linear_decoder_hidden,
        conv_hidden=conv_hidden,
        transformer_heads=transformer_heads,
        transformer_beta=transformer_beta,
        p_drop=p_drop,
        dec_cluster_n=dec_cluster_n,
    )

    adata.obsm["stMIMS_embed"] = stmims_embed
    save_embedding(runner, sample_id, stmims_embed)
    return adata


def save_domain_outputs(
    adata,
    exp_results_dir: str,
    sample_id: str,
    metrics_dict: Optional[Dict[str, float]] = None,
    figure_title: Optional[str] = None,
    save_labels: bool = True,
) -> Tuple[Optional[str], str, Optional[str]]:
    """Save metrics, spatial plots, and domain labels."""

    metrics_save_path = None
    if metrics_dict is not None:
        metrics_save_path = os.path.join(exp_results_dir, f"{sample_id}_metrics.csv")
        pd.DataFrame([metrics_dict]).to_csv(metrics_save_path, index=False)
        print(f"Metrics saved to: {metrics_save_path}")

    sc.pl.spatial(
        adata,
        color=["stMIMS_refine_domain"],
        frameon=False,
        spot_size=150,
        title=figure_title or f"Spatial Domains - {sample_id}",
        show=False,
    )

    fig_path = os.path.join(exp_results_dir, f"{sample_id}_domains.svg")
    plt.savefig(fig_path, bbox_inches="tight", dpi=300)
    plt.close()

    label_path = None
    if save_labels:
        label_path = os.path.join(exp_results_dir, f"{sample_id}_domain_labels.csv")
        pd.DataFrame(
            {
                "barcode": adata.obs_names,
                "stMIMS_refine_domain": adata.obs["stMIMS_refine_domain"].astype(str).values,
            }
        ).to_csv(label_path, index=False)

    print(f"Analysis complete! Figure saved to: {fig_path}")
    if label_path is not None:
        print(f"Domain labels saved to: {label_path}")
    return metrics_save_path, fig_path, label_path


def extract_omiclip_features(
    sample_results_dir: str,
    image_crop_dir: str,
    data_dir: str,
    sample_id: str,
    model_path: str,
    crop_size: int,
    target_size: int,
    pca_components: int,
    *,
    load_adata: Optional[Callable[[bool], sc.AnnData]] = None,
) -> str:
    """Extract and save OmiCLIP features. The custom loader flag controls whether to load the full image."""

    print("\n==================== Step 1: OmiCLIP feature extraction ====================\n")

    os.makedirs(sample_results_dir, exist_ok=True)
    os.makedirs(image_crop_dir, exist_ok=True)
    save_path = os.path.join(sample_results_dir, f"{sample_id}_omiclip_raw_features.pt")

    if os.path.exists(save_path):
        manifest_path = os.path.join(image_crop_dir, "crop_manifest.csv")
        expected_spots = load_adata(False).obs_names.tolist() if load_adata is not None else None
        cache_is_valid = False
        if os.path.exists(manifest_path):
            try:
                cached_pack = torch.load(save_path, map_location="cpu")
                manifest = pd.read_csv(manifest_path)
                cached_spots = [str(item) for item in cached_pack.get("spot_ids", [])]
                manifest_spots = manifest["spot_id"].astype(str).tolist() if "spot_id" in manifest else []
                manifest_paths = manifest["path"].astype(str).tolist() if "path" in manifest else []
                cache_is_valid = (
                    bool(cached_spots)
                    and cached_spots == manifest_spots
                    and (expected_spots is None or cached_spots == expected_spots)
                    and "path" in manifest
                    and all(os.path.exists(path) for path in manifest_paths)
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Cached OmiCLIP validation failed: {exc!r}")

        if cache_is_valid:
            print(f"OmiCLIP raw features already exist: {save_path}")
            print(f"Image crop directory reused: {image_crop_dir}")
            return save_path
        print("Cached OmiCLIP features or image crops are stale; recomputing ordered patches.")

    if load_adata is None:
        runner = create_domain_runner(sample_results_dir)
        adata = runner.load_adata(
            platform="Visium",
            data_path=data_dir,
            data_name=sample_id,
        )
    else:
        adata = load_adata(True)

    adata = image_crop(
        adata,
        save_path=image_crop_dir,
        crop_size=crop_size,
        target_size=target_size,
        verbose=True,
        image_mode="RGB" if load_adata is not None else None,
        compact_manifest=load_adata is not None,
    )

    extractor = ImageFeatureExtractor(
        adata,
        pca_components=pca_components,
        Type="OmiCLIP",
        model_path=model_path,
        verbose=True,
    )
    adata = extractor.extract_image_feat()

    features = {
        "image_feat": adata.obsm["image_feat"],
        "image_feat_pca": adata.obsm["image_feat_pca"],
        "spot_ids": adata.obs_names.tolist(),
    }
    if load_adata is not None:
        features["crop_manifest"] = os.path.join(image_crop_dir, "crop_manifest.csv")
    torch.save(features, save_path)

    print(f"Saved OmiCLIP raw features to: {save_path}")
    print(f"Image crops saved to: {image_crop_dir}")
    return save_path


def extract_simclr_features(
    image_crop_dir: str,
    exp_results_dir: str,
    sample_id: str,
    seed: int,
    device: str,
    pca_components: int,
    temperature: float,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    feature_dim: int,
    hidden_dim: int,
    projection_dim: int,
) -> str:
    """Train the SimCLR projection head and save image features."""

    print("\n==================== Step 2: SimCLR feature learning ====================\n")

    if not os.path.exists(image_crop_dir):
        raise FileNotFoundError(f"Image crop directory not found: {image_crop_dir}")

    extractor = SimCLRFeatureExtractor(device=device, pca_components=pca_components)
    features = extractor.extract_features(image_crop_dir)

    print("Initial feature extraction done.")
    print(f"Initial original features shape: {features['original'].shape}")
    print(f"Aug1 features shape: {features['aug1'].shape}")
    print(f"Aug2 features shape: {features['aug2'].shape}")

    model = SimCLRModel(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        projection_dim=projection_dim,
    ).to(device)

    loss_fn = ContrastiveLoss(temperature=temperature)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    trainer = SimCLRTrainer(model, loss_fn, optimizer, device=device)
    trained_model = trainer.train(
        features,
        epochs=epochs,
        batch_size=batch_size,
    )

    trained_model.eval()
    with torch.no_grad():
        original_tensor = torch.as_tensor(features["original"], dtype=torch.float32, device=device)
        trained_features = trained_model(original_tensor).cpu().numpy().astype(np.float32)

    pca_n = min(pca_components, trained_features.shape[0], trained_features.shape[1])
    pca = PCA(n_components=pca_n, random_state=seed)
    trained_features_pca = pca.fit_transform(trained_features).astype(np.float32)

    save_path = os.path.join(exp_results_dir, f"{sample_id}_simclr_raw_features.pt")
    torch.save(
        {
            "sample_id": sample_id,
            "filenames": features.get("filenames"),
            "image_feat": trained_features,
            "image_feat_pca": trained_features_pca,
            "resnet_raw_feat": features["original"],
            "resnet_raw_feat_pca": features["pca"],
        },
        save_path,
    )

    print("\n=== Saved SimCLR Feature Dimensions ===")
    print(f"image_feat shape: {trained_features.shape}")
    print(f"image_feat_pca shape: {trained_features_pca.shape}")
    print(f"raw ResNet feature shape: {features['original'].shape}")
    print(f"raw ResNet PCA shape: {features['pca'].shape}")
    print(f"\nFeatures for sample {sample_id} saved to: {save_path}")
    return save_path


def run_fusion_domain_analysis(
    omiclip_path: str,
    simclr_path: str,
    exp_results_dir: str,
    sample_id: str,
    data_dir: str,
    seed: int,
    fusion_dim: int,
    fusion_pca_dim: int,
    fusion_epochs: int,
    fusion_lr: float,
    fusion_batch_size: int,
    pca_n_comps: int,
    conv_type: str,
    linear_encoder_hidden,
    linear_decoder_hidden,
    conv_hidden,
    transformer_heads: int,
    transformer_beta: bool,
    p_drop: float,
    dec_cluster_n: int,
    exp_id: Optional[int] = None,
    save_labels: bool = True,
) -> None:
    """Fuse image features, train the model, and evaluate the resulting domains."""

    print("\n==================== Step 3: Gated fusion + Representation Learning ====================\n")

    gt, valid_mask, n_domains = load_ground_truth(data_dir, sample_id)
    fused_raw, fused_pca = generate_fused_features(
        omiclip_path=omiclip_path,
        simclr_path=simclr_path,
        exp_results_dir=exp_results_dir,
        sample_id=sample_id,
        seed=seed,
        hidden_dim=fusion_dim,
        pca_dim=fusion_pca_dim,
        epochs=fusion_epochs,
        learning_rate=fusion_lr,
        batch_size=fusion_batch_size,
    )

    runner, adata = load_sample_adata(exp_results_dir, data_dir, sample_id)
    adata = attach_image_features(adata, fused_raw, fused_pca)
    adata = generate_stmims_embedding(
        runner,
        adata,
        sample_id=sample_id,
        pca_n_comps=pca_n_comps,
        conv_type=conv_type,
        linear_encoder_hidden=linear_encoder_hidden,
        linear_decoder_hidden=linear_decoder_hidden,
        conv_hidden=conv_hidden,
        transformer_heads=transformer_heads,
        transformer_beta=transformer_beta,
        p_drop=p_drop,
        dec_cluster_n=dec_cluster_n,
    )
    adata = runner.cluster_domains(
        adata,
        n_domains=n_domains,
        priori=True,
    )

    metrics_dict = evaluate_domains(adata, gt, valid_mask)
    metrics_dict["seed"] = seed
    metrics_dict["sample_id"] = sample_id
    metrics_dict["exp_id"] = exp_id

    save_domain_outputs(
        adata,
        exp_results_dir=exp_results_dir,
        sample_id=sample_id,
        metrics_dict=metrics_dict,
        save_labels=save_labels,
    )


def run_experiment(
    exp_id: int,
    omiclip_path: str,
    sample_results_dir: str,
    image_crop_dir: str,
    data_dir: str,
    sample_id: str,
    seed: int,
    simclr_device: str,
    simclr_pca_components: int,
    temperature: float,
    learning_rate: float,
    simclr_epochs: int,
    simclr_batch_size: int,
    feature_dim: int,
    hidden_dim: int,
    projection_dim: int,
    fusion_dim: int,
    fusion_pca_dim: int,
    fusion_epochs: int,
    fusion_lr: float,
    fusion_batch_size: int,
    pca_n_comps: int,
    conv_type: str,
    linear_encoder_hidden,
    linear_decoder_hidden,
    conv_hidden,
    transformer_heads: int,
    transformer_beta: bool,
    p_drop: float,
    dec_cluster_n: int,
    analysis_runner: Optional[Callable[..., None]] = None,
    exp_dir_name: Optional[str] = None,
) -> None:

    analysis_runner = analysis_runner or run_fusion_domain_analysis
    experiment_name = exp_dir_name or f"exp_{exp_id}"

    print("\n" + "=" * 80)
    print(f"Starting experiment {experiment_name}")
    print("=" * 80 + "\n")

    exp_results_dir = os.path.join(sample_results_dir, experiment_name)
    os.makedirs(exp_results_dir, exist_ok=True)

    seed_everything(seed)
    print(f"Experiment id: {experiment_name}")
    print(f"Experiment seed: {seed}")
    print(f"Experiment results dir: {exp_results_dir}")

    simclr_path = extract_simclr_features(
        image_crop_dir=image_crop_dir,
        exp_results_dir=exp_results_dir,
        sample_id=sample_id,
        seed=seed,
        device=simclr_device,
        pca_components=simclr_pca_components,
        temperature=temperature,
        learning_rate=learning_rate,
        epochs=simclr_epochs,
        batch_size=simclr_batch_size,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        projection_dim=projection_dim,
    )
    analysis_runner(
        omiclip_path=omiclip_path,
        simclr_path=simclr_path,
        exp_results_dir=exp_results_dir,
        sample_id=sample_id,
        data_dir=data_dir,
        seed=seed,
        fusion_dim=fusion_dim,
        fusion_pca_dim=fusion_pca_dim,
        fusion_epochs=fusion_epochs,
        fusion_lr=fusion_lr,
        fusion_batch_size=fusion_batch_size,
        pca_n_comps=pca_n_comps,
        conv_type=conv_type,
        linear_encoder_hidden=linear_encoder_hidden,
        linear_decoder_hidden=linear_decoder_hidden,
        conv_hidden=conv_hidden,
        transformer_heads=transformer_heads,
        transformer_beta=transformer_beta,
        p_drop=p_drop,
        dec_cluster_n=dec_cluster_n,
        exp_id=exp_id,
    )
