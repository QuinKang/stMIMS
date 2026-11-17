"""Run one stMIMS experiment on the Stereo-seq mouse olfactory bulb."""

from __future__ import annotations

import argparse
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import re
import signal
import subprocess
import sys
import time
import warnings
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# ============================== USER SETTINGS ==============================
PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_ID = "Mouse_Olfactory"

SEED = 42

DATA_ROOT = PROJECT_ROOT / "data" / "stereo-seq"
SAMPLE_DIR = DATA_ROOT / SAMPLE_ID
H5AD_PATH = SAMPLE_DIR / "filtered_feature_bc_matrix.h5ad"
POSITION_PATH = SAMPLE_DIR / "spatial" / "tissue_positions_list.csv"
IMAGE_PATH = SAMPLE_DIR / "spatial" / "crop.png"
OMICLIP_WEIGHTS = PROJECT_ROOT / "checkpoints" / "checkpoint.pt"

RESULTS_ROOT = PROJECT_ROOT / "Results"
SAMPLE_RESULTS_DIR = RESULTS_ROOT / "stereo-seq" / SAMPLE_ID
IMAGE_CROP_DIR = RESULTS_ROOT / "Image_crop" / SAMPLE_ID
# The published Mouse Olfactory Stereo-seq benchmark contains seven anatomical
# layers. This prior fixes only the number of Leiden domains; no labels are used.
N_DOMAINS = 7
DEC_CLUSTER_N = 7
REFINE_SHAPE = "square"

CROP_SIZE = 32
TARGET_SIZE = 224
METRIC_SAMPLE_SIZE = 5000

# Feature extraction, fusion and encoder settings
OMICLIP_PCA_COMPONENTS = 50
SIMCLR_PCA_COMPONENTS = 50
TEMPERATURE = 0.07
LEARNING_RATE = 1e-3
SIMCLR_EPOCHS = 200
SIMCLR_BATCH_SIZE = 256
FEATURE_DIM = 2048
HIDDEN_DIM = 512
PROJECTION_DIM = 128
FUSION_DIM = 64
FUSION_PCA_DIM = 50
FUSION_EPOCHS = 300
FUSION_LR = 1e-3
FUSION_BATCH_SIZE = 512

CONV_TYPE = "TransformerConv"
LINEAR_ENCODER_HIDDEN = [64, 32]
LINEAR_DECODER_HIDDEN = [64]
CONV_HIDDEN = [64, 32]
TRANSFORMER_HEADS = 4
TRANSFORMER_BETA = True
P_DROP = 0.1
PCA_N_COMPS = 200

PROCESS_TERMINATION_GRACE_SECONDS = 10
WORKER_TIMEOUT_SECONDS = None

def validate_paths() -> None:
    required = [H5AD_PATH, POSITION_PATH, IMAGE_PATH, OMICLIP_WEIGHTS]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required input files are missing:\n" + "\n".join(missing))


def terminate_process_group(pgid: int) -> None:
    if os.name != "posix":
        return
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + PROCESS_TERMINATION_GRACE_SECONDS
        while time.monotonic() < deadline:
            os.killpg(pgid, 0)
            time.sleep(0.2)
        os.killpg(pgid, signal.SIGKILL)


def launch_experiment() -> None:
    validate_paths()
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    env = dict(os.environ, PYTHONHASHSEED=str(SEED))
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        return_code = process.wait(timeout=WORKER_TIMEOUT_SECONDS)
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Worker for seed {SEED} timed out.") from exc
    finally:
        terminate_process_group(process.pid)


def normalize_barcode(value: object) -> str:
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def read_mouse_positions():
    import pandas as pd

    position = pd.read_csv(POSITION_PATH)
    required = {"barcode", "pxl_row_in_fullres", "pxl_col_in_fullres"}
    if not required.issubset(position.columns):
        raise ValueError(
            f"Unsupported position columns in {POSITION_PATH}: {position.columns.tolist()}"
        )
    barcodes = position["barcode"].map(normalize_barcode)
    if not barcodes.str.startswith("Spot_").any():
        barcodes = "Spot_" + barcodes
    position = position.assign(_spot_id=barcodes).drop_duplicates("_spot_id")
    position = position.set_index("_spot_id")
    position["imagecol_raw"] = pd.to_numeric(position["pxl_col_in_fullres"], errors="raise")
    position["imagerow_raw"] = pd.to_numeric(position["pxl_row_in_fullres"], errors="raise")
    return position


def tissue_bbox(gray_image) -> Tuple[float, float, float, float]:
    import numpy as np

    positive = gray_image[gray_image > 0]
    if positive.size == 0:
        raise ValueError(f"Registered image has no non-zero pixels: {IMAGE_PATH}")
    threshold = max(3.0, float(np.quantile(positive, 0.10)))
    rows, cols = np.where(gray_image >= threshold)
    if rows.size < 100:
        raise ValueError("Could not detect tissue extent in crop.png.")
    left, right = np.quantile(cols, [0.002, 0.998])
    top, bottom = np.quantile(rows, [0.002, 0.998])
    return float(left), float(top), float(right), float(bottom)


def transform_coordinates(raw_coords, transform_name: str, bbox):
    import numpy as np

    coords = np.asarray(raw_coords, dtype=float).copy()
    if transform_name.startswith("swap"):
        coords = coords[:, ::-1]
    if "flip_x" in transform_name:
        coords[:, 0] = coords[:, 0].min() + coords[:, 0].max() - coords[:, 0]
    if "flip_y" in transform_name:
        coords[:, 1] = coords[:, 1].min() + coords[:, 1].max() - coords[:, 1]

    source_min = coords.min(axis=0)
    source_span = np.maximum(coords.max(axis=0) - source_min, 1e-12)
    left, top, right, bottom = bbox
    target_span = np.asarray([right - left, bottom - top], dtype=float)
    scale = float(np.min(target_span / source_span))
    fitted_span = source_span * scale
    offset = np.asarray(
        [left + (target_span[0] - fitted_span[0]) / 2, top + (target_span[1] - fitted_span[1]) / 2]
    )
    mapped = (coords - source_min) * scale + offset
    return mapped, scale, offset


def register_coordinates_to_crop(raw_coords, image_array):
    import numpy as np
    from scipy.ndimage import gaussian_filter

    gray = np.asarray(image_array, dtype=float).mean(axis=2)
    bbox = tissue_bbox(gray)
    smooth = gaussian_filter(gray / max(float(gray.max()), 1.0), sigma=3.0)
    candidates = [
        "identity",
        "flip_x",
        "flip_y",
        "flip_x_flip_y",
        "swap",
        "swap_flip_x",
        "swap_flip_y",
        "swap_flip_x_flip_y",
    ]
    scored = []
    for name in candidates:
        mapped, scale, offset = transform_coordinates(raw_coords, name, bbox)
        cols = np.clip(np.rint(mapped[:, 0]).astype(int), 0, smooth.shape[1] - 1)
        rows = np.clip(np.rint(mapped[:, 1]).astype(int), 0, smooth.shape[0] - 1)
        sampled = smooth[rows, cols]
        score = float(sampled.mean() + 0.20 * np.mean(sampled > 0.08))
        scored.append(
            {
                "transform": name,
                "score": score,
                "scale": scale,
                "offset": [float(offset[0]), float(offset[1])],
                "coords": mapped,
            }
        )
    best = max(scored, key=lambda item: item["score"])
    metadata = {
        "source_image": str(IMAGE_PATH),
        "method": "isotropic affine fit with orientation selected by tissue overlap",
        "selected_transform": best["transform"],
        "selected_score": best["score"],
        "scale": best["scale"],
        "offset": best["offset"],
        "tissue_bbox": list(bbox),
        "candidate_scores": {
            item["transform"]: item["score"] for item in sorted(scored, key=lambda x: x["transform"])
        },
    }
    return best["coords"], metadata


def save_registration_qa(image_array, registered_coords, metadata) -> None:
    import matplotlib.pyplot as plt

    SAMPLE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = SAMPLE_RESULTS_DIR / f"{SAMPLE_ID}_coordinate_registration.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    qa_path = SAMPLE_RESULTS_DIR / f"{SAMPLE_ID}_coordinate_registration.svg"
    if not qa_path.exists():
        fig, ax = plt.subplots(figsize=(8.2, 7.0))
        ax.imshow(image_array, cmap="gray")
        ax.scatter(
            registered_coords[:, 0],
            registered_coords[:, 1],
            s=1.2,
            c="#E64B35",
            alpha=0.28,
            linewidths=0,
        )
        ax.set_title(f"Coordinate registration - {SAMPLE_ID}")
        ax.set_axis_off()
        fig.savefig(qa_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def load_mouse_olfactory_adata(load_image: bool = True):
    import numpy as np
    import scanpy as sc
    from PIL import Image

    from src.utils import init_spatial_metadata

    adata = sc.read_h5ad(H5AD_PATH)
    adata.var_names_make_unique()
    adata.obs_names = adata.obs_names.astype(str)
    position = read_mouse_positions()
    missing = adata.obs_names.difference(position.index)
    if len(missing):
        raise ValueError(
            f"{len(missing)} AnnData spots are absent from tissue_positions_list.csv; "
            f"first missing IDs: {missing[:5].tolist()}"
        )

    aligned = position.loc[adata.obs_names]
    position_coords = aligned[["imagecol_raw", "imagerow_raw"]].to_numpy(dtype=float)
    if "spatial" in adata.obsm:
        h5ad_coords = np.asarray(adata.obsm["spatial"], dtype=float)
        if h5ad_coords.shape != position_coords.shape:
            raise ValueError("AnnData spatial coordinates have an unexpected shape.")
        max_delta = float(np.max(np.abs(h5ad_coords - position_coords)))
        if max_delta > 1e-6:
            raise ValueError(
                "AnnData and tissue_positions_list.csv coordinates disagree; "
                f"maximum absolute difference is {max_delta:.6f}."
            )
    raw_coords = position_coords

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(IMAGE_PATH) as image:
        image_array = np.asarray(image.convert("RGB"))
    registered_coords, registration = register_coordinates_to_crop(raw_coords, image_array)
    save_registration_qa(image_array, registered_coords, registration)

    adata.obsm["spatial_raw"] = raw_coords
    adata.obsm["spatial"] = registered_coords
    adata.obs["imagecol_raw"] = raw_coords[:, 0]
    adata.obs["imagerow_raw"] = raw_coords[:, 1]
    adata.obs["imagecol"] = registered_coords[:, 0]
    adata.obs["imagerow"] = registered_coords[:, 1]
    metadata_image = image_array if load_image else np.full((1, 1, 3), 255, dtype=np.uint8)
    init_spatial_metadata(
        adata=adata,
        library_id=SAMPLE_ID,
        quality="hires",
        image_array=metadata_image,
        scale=1.0,
        spot_diameter_fullres=CROP_SIZE,
    )
    return adata


def resolution_grid() -> Iterable[float]:
    import numpy as np

    low = np.arange(0.005, 0.10, 0.005)
    regular = np.arange(0.10, 3.01, 0.05)
    return [float(value) for value in np.concatenate((low, regular))]


def leiden_cluster_count(adata, resolution: float, seed: int, key: str) -> int:
    import scanpy as sc

    sc.tl.leiden(
        adata,
        resolution=float(resolution),
        random_state=seed,
        key_added=key,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    return int(adata.obs[key].astype(str).nunique())


def find_exact_domain_resolution(runner, adata, seed: int) -> Tuple[float, List[Dict[str, object]]]:
    import numpy as np

    runner.ensure_neighbors(adata, "stMIMS_embed")
    key = "_tmp_mouse_olfactory_leiden"
    records = []
    for resolution in resolution_grid():
        count = leiden_cluster_count(adata, resolution, seed, key)
        records.append({"resolution": resolution, "n_clusters": count})

    exact = [record for record in records if record["n_clusters"] == N_DOMAINS]
    if exact:
        low = max(0.001, min(record["resolution"] for record in exact) - 0.05)
        high = max(record["resolution"] for record in exact) + 0.05
    else:
        brackets = []
        ordered = sorted(records, key=lambda item: item["resolution"])
        for left, right in zip(ordered[:-1], ordered[1:]):
            left_gap = int(left["n_clusters"]) - N_DOMAINS
            right_gap = int(right["n_clusters"]) - N_DOMAINS
            if left_gap * right_gap <= 0:
                brackets.append((float(left["resolution"]), float(right["resolution"])))
        if not brackets:
            nearest = min(records, key=lambda item: abs(int(item["n_clusters"]) - N_DOMAINS))
            if key in adata.obs:
                del adata.obs[key]
            raise RuntimeError(
                f"No Leiden interval brackets {N_DOMAINS} domains. Closest result: "
                f"resolution={nearest['resolution']:.3f}, clusters={nearest['n_clusters']}."
            )
        low = min(item[0] for item in brackets)
        high = max(item[1] for item in brackets)

    known = {round(float(item["resolution"]), 6) for item in records}
    for resolution in np.arange(low, high + 0.0005, 0.0025):
        rounded = round(float(resolution), 6)
        if rounded in known:
            continue
        count = leiden_cluster_count(adata, rounded, seed, key)
        records.append({"resolution": rounded, "n_clusters": count})

    exact = sorted(
        [record for record in records if record["n_clusters"] == N_DOMAINS],
        key=lambda item: float(item["resolution"]),
    )
    if key in adata.obs:
        del adata.obs[key]
    if not exact:
        nearest = min(records, key=lambda item: abs(int(item["n_clusters"]) - N_DOMAINS))
        raise RuntimeError(
            f"No exact {N_DOMAINS}-domain Leiden resolution found. Closest result: "
            f"resolution={nearest['resolution']:.4f}, clusters={nearest['n_clusters']}."
        )

    # Choose the middle of the exact-count plateau, without optimizing SC/DB.
    selected = float(exact[len(exact) // 2]["resolution"])
    return selected, sorted(records, key=lambda item: float(item["resolution"]))


def efficient_spatial_refinement(labels, spatial_coords, shape: str = REFINE_SHAPE):
    import numpy as np
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels, dtype=str)
    num_nbs = 6 if shape == "hexagon" else 4
    neighbors = NearestNeighbors(n_neighbors=num_nbs + 1).fit(spatial_coords)
    # Passing the coordinates explicitly keeps the query spot itself in the
    # neighborhood, matching the original refine() voting rule.
    indices = neighbors.kneighbors(spatial_coords, return_distance=False)
    refined = labels.copy()
    for row_index, neighbor_indices in enumerate(indices):
        votes = Counter(labels[neighbor_indices])
        self_label = labels[row_index]
        if votes[self_label] < num_nbs / 2 and max(votes.values()) > num_nbs / 2:
            refined[row_index] = votes.most_common(1)[0][0]
    return refined.tolist()


def strict_seven_domain_clustering(runner, adata):
    import pandas as pd
    import scanpy as sc

    seed = int(getattr(runner, "experiment_seed", os.environ.get("PYTHONHASHSEED", 42)))
    resolution, search_records = find_exact_domain_resolution(runner, adata, seed)
    sc.tl.leiden(
        adata,
        resolution=resolution,
        random_state=seed,
        key_added="stMIMS_domain",
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    raw_labels = adata.obs["stMIMS_domain"].astype(str).tolist()
    raw_count = int(pd.Series(raw_labels).nunique())
    if raw_count != N_DOMAINS:
        raise RuntimeError(f"Expected {N_DOMAINS} raw Leiden domains, found {raw_count}.")

    refined = efficient_spatial_refinement(raw_labels, adata.obsm["spatial"])
    refined_count = int(pd.Series(refined).nunique())
    use_refined = refined_count == N_DOMAINS
    final_labels = refined if use_refined else raw_labels
    categories = sorted(pd.Series(final_labels).unique(), key=lambda value: int(value))
    adata.obs["stMIMS_refine_domain"] = pd.Categorical(
        final_labels, categories=categories, ordered=True
    )
    adata.uns["mouse_olfactory_clustering"] = {
        "target_domains": N_DOMAINS,
        "leiden_resolution": resolution,
        "pre_refine_domains": raw_count,
        "post_refine_domains": refined_count,
        "used_spatial_refinement": use_refined,
        "resolution_selection": "middle of exact-count plateau; SC/DB were not optimized",
        "resolution_search": search_records,
    }
    print(
        f"Selected resolution {resolution:.4f}; raw domains={raw_count}, "
        f"refined domains={refined_count}, refinement used={use_refined}."
    )
    return adata


def calculate_and_save_metrics(adata, exp_results_dir: str, sample_id: str, label_key: str):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import davies_bouldin_score, silhouette_score

    embedding = np.asarray(adata.obsm["stMIMS_embed"], dtype=float)
    labels = adata.obs[label_key].astype(str).to_numpy()
    n_spots = int(adata.n_obs)
    n_clusters = int(pd.Series(labels).nunique())
    if not 2 <= n_clusters < n_spots:
        raise ValueError(f"SC/DB require 2 to n-1 clusters, found {n_clusters}.")
    seed = int(os.environ.get("PYTHONHASHSEED", 42))
    sample_size = min(METRIC_SAMPLE_SIZE, n_spots)
    metrics = {
        "sample_id": sample_id,
        "exp_id": f"seed_{seed}",
        "seed": seed,
        "label_key": label_key,
        "n_spots": n_spots,
        "n_clusters": n_clusters,
        "SC": float(
            silhouette_score(
                embedding,
                labels,
                sample_size=sample_size,
                random_state=seed,
            )
        ),
        "DB": float(davies_bouldin_score(embedding, labels)),
        "silhouette_sample_size": sample_size,
    }
    metrics["silhouette_score"] = metrics["SC"]
    metrics["davies_bouldin_score"] = metrics["DB"]

    output_dir = Path(exp_results_dir)
    metric_file = output_dir / f"{sample_id}_unsupervised_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metric_file, index=False)
    counts = (
        adata.obs[label_key]
        .value_counts(sort=False)
        .rename_axis(label_key)
        .reset_index(name="n_spots")
    )
    counts.to_csv(output_dir / f"{sample_id}_domain_counts.csv", index=False)
    with (output_dir / f"{sample_id}_clustering_details.json").open("w", encoding="utf-8") as handle:
        json.dump(adata.uns["mouse_olfactory_clustering"], handle, indent=2)
    print(f"SC={metrics['SC']:.4f}, DB={metrics['DB']:.4f}")
    print(f"Metrics saved to: {metric_file}")
    return metrics


def save_spatial_outputs(adata, exp_results_dir: str, sample_id: str, label_key="stMIMS_refine_domain"):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from PIL import Image

    output_dir = Path(exp_results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    calculate_and_save_metrics(adata, exp_results_dir, sample_id, label_key)

    labels = adata.obs[label_key].astype(str)
    categories = sorted(labels.unique(), key=lambda value: int(value))
    coords = np.asarray(adata.obsm["spatial"], dtype=float)
    raw_coords = np.asarray(adata.obsm["spatial_raw"], dtype=float)
    palette = plt.get_cmap("tab10")
    colors = {category: palette(index) for index, category in enumerate(categories)}

    def draw_domains(ax, include_image: bool) -> None:
        if include_image:
            with Image.open(IMAGE_PATH) as image:
                ax.imshow(image.convert("RGB"))
        for category in categories:
            mask = labels.to_numpy() == category
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=3.2,
                c=[colors[category]],
                label=category,
                linewidths=0,
                alpha=0.90,
            )
        ax.set_xlim(0, 670)
        ax.set_ylim(570, 0)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.legend(
            title="Domain",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=False,
            markerscale=3.0,
        )

    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    draw_domains(ax, include_image=False)
    ax.set_title(f"Spatial Domains - {sample_id}")
    domain_path = output_dir / f"{sample_id}_domains.svg"
    fig.savefig(domain_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    draw_domains(ax, include_image=True)
    ax.set_title(f"Spatial Domains on Tissue - {sample_id}")
    overlay_path = output_dir / f"{sample_id}_domains_on_tissue.svg"
    fig.savefig(overlay_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    label_path = output_dir / f"{sample_id}_domain_labels.csv"
    pd.DataFrame(
        {
            "barcode": adata.obs_names,
            label_key: labels.to_numpy(),
            "imagecol": coords[:, 0],
            "imagerow": coords[:, 1],
            "imagecol_raw": raw_coords[:, 0],
            "imagerow_raw": raw_coords[:, 1],
        }
    ).to_csv(label_path, index=False)
    print(f"Spatial domain figure saved to: {domain_path}")
    print(f"Tissue overlay saved to: {overlay_path}")
    print(f"Domain labels saved to: {label_path}")
    return str(domain_path), str(label_path)


def extract_stereo_omiclip_features() -> str:
    from src.main import extract_omiclip_features

    return extract_omiclip_features(
        sample_results_dir=str(SAMPLE_RESULTS_DIR),
        image_crop_dir=str(IMAGE_CROP_DIR),
        data_dir=str(DATA_ROOT),
        sample_id=SAMPLE_ID,
        model_path=str(OMICLIP_WEIGHTS),
        crop_size=CROP_SIZE,
        target_size=TARGET_SIZE,
        pca_components=OMICLIP_PCA_COMPONENTS,
        load_adata=load_mouse_olfactory_adata,
    )


def run_stereo_domain_analysis(omiclip_path: str, simclr_path: str, exp_results_dir: str, seed: int) -> None:
    import pandas as pd
    import torch

    from src.fusion import generate_fused_features
    from src.main import attach_image_features, create_domain_runner, generate_stmims_embedding

    print("\n==================== Step 3: Gated fusion + TransformerConv encoder ====================\n")

    fused_raw, fused_pca = generate_fused_features(
        omiclip_path=omiclip_path,
        simclr_path=simclr_path,
        exp_results_dir=exp_results_dir,
        sample_id=SAMPLE_ID,
        seed=seed,
        hidden_dim=FUSION_DIM,
        pca_dim=FUSION_PCA_DIM,
        epochs=FUSION_EPOCHS,
        learning_rate=FUSION_LR,
        batch_size=FUSION_BATCH_SIZE,
    )

    runner = create_domain_runner(exp_results_dir)
    runner.experiment_seed = seed
    adata = load_mouse_olfactory_adata(load_image=False)
    if fused_raw.shape[0] != adata.n_obs:
        raise ValueError(
            f"Fused feature rows ({fused_raw.shape[0]}) do not match AnnData spots ({adata.n_obs})."
        )

    omiclip_pack = torch.load(omiclip_path, map_location="cpu")
    spot_ids = [str(item) for item in omiclip_pack.get("spot_ids", [])]
    if spot_ids and spot_ids != adata.obs_names.tolist():
        raise ValueError("OmiCLIP spot order does not match AnnData order.")

    adata = attach_image_features(adata, fused_raw, fused_pca)
    adata = generate_stmims_embedding(
        runner,
        adata,
        sample_id=SAMPLE_ID,
        pca_n_comps=PCA_N_COMPS,
        conv_type=CONV_TYPE,
        linear_encoder_hidden=LINEAR_ENCODER_HIDDEN,
        linear_decoder_hidden=LINEAR_DECODER_HIDDEN,
        conv_hidden=CONV_HIDDEN,
        transformer_heads=TRANSFORMER_HEADS,
        transformer_beta=TRANSFORMER_BETA,
        p_drop=P_DROP,
        dec_cluster_n=DEC_CLUSTER_N,
    )

    adata = strict_seven_domain_clustering(runner, adata)

    save_spatial_outputs(
        adata,
        exp_results_dir=exp_results_dir,
        sample_id=SAMPLE_ID,
    )

    clustering = adata.uns["mouse_olfactory_clustering"]
    clustering["resolution_search"] = pd.DataFrame(clustering["resolution_search"])
    adata.write(os.path.join(exp_results_dir, f"{SAMPLE_ID}_stmims_result.h5ad"), compression="gzip")


def run_worker(seed: int) -> None:
    validate_paths()
    os.environ["PYTHONHASHSEED"] = str(seed)

    import matplotlib.pyplot as plt
    import torch
    from pandas.errors import PerformanceWarning

    from src.main import extract_simclr_features
    from src.utils import seed_everything

    seed_everything(seed)
    SAMPLE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_CROP_DIR.mkdir(parents=True, exist_ok=True)
    experiment_id = f"seed_{seed}"
    experiment_dir = SAMPLE_RESULTS_DIR / experiment_id
    print(f"Sample: {SAMPLE_ID}")
    print(f"Experiment: {experiment_id}")
    print(f"Seed: {seed}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Results: {experiment_dir}")

    omiclip_path = extract_stereo_omiclip_features()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    exp_results_dir = str(experiment_dir)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="DataFrame is highly fragmented.*",
            category=PerformanceWarning,
            module=r"src\.simclr$",
        )
        simclr_path = extract_simclr_features(
            image_crop_dir=str(IMAGE_CROP_DIR),
            exp_results_dir=exp_results_dir,
            sample_id=SAMPLE_ID,
            seed=seed,
            device=device,
            pca_components=SIMCLR_PCA_COMPONENTS,
            temperature=TEMPERATURE,
            learning_rate=LEARNING_RATE,
            epochs=SIMCLR_EPOCHS,
            batch_size=SIMCLR_BATCH_SIZE,
            feature_dim=FEATURE_DIM,
            hidden_dim=HIDDEN_DIM,
            projection_dim=PROJECTION_DIM,
        )
    run_stereo_domain_analysis(omiclip_path, simclr_path, exp_results_dir, seed)
    plt.close("all")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_inputs() -> None:
    validate_paths()
    adata = load_mouse_olfactory_adata(load_image=False)
    print(f"AnnData shape: {adata.shape}")
    print(f"Registered coordinate shape: {adata.obsm['spatial'].shape}")
    print(f"Target domain count: {N_DOMAINS}")
    print("Input and coordinate-alignment checks passed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check-inputs", action="store_true", help="Validate files and registration only.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_inputs:
        check_inputs()
        return
    if args.worker:
        run_worker(SEED)
    else:
        launch_experiment()



if __name__ == "__main__":
    main()
