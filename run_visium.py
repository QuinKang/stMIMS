"""Run a Visium experiment."""

import warnings
warnings.filterwarnings("ignore")
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import warnings
from pathlib import Path

import torch

from src.main import (
    extract_omiclip_features,
    run_experiment as execute_stmims_experiment,
)

warnings.filterwarnings("ignore")

# ===== Paths =====
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = str(PROJECT_ROOT / "data" / "DLPFC")
SAMPLE_ID = "151673"
OMICLIP_WEIGHTS = str(PROJECT_ROOT / "checkpoints" / "checkpoint.pt")

GLOBAL_RESULTS_DIR = str(PROJECT_ROOT / "Results")
BASE_RESULTS_DIR = os.path.join(GLOBAL_RESULTS_DIR, "DLPFC")
SAMPLE_RESULTS_DIR = os.path.join(BASE_RESULTS_DIR, SAMPLE_ID)
IMAGE_CROP_DIR = os.path.join(GLOBAL_RESULTS_DIR, "Image_crop", SAMPLE_ID)

# ===== Experiment settings =====
SEED = 42

# ===== OmiCLIP settings =====
CROP_SIZE = 50
TARGET_SIZE = 224
OMICLIP_PCA_COMPONENTS = 50

# ===== SimCLR settings =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIMCLR_PCA_COMPONENTS = 50
TEMPERATURE = 0.07
LEARNING_RATE = 1e-3
SIMCLR_EPOCHS = 200
SIMCLR_BATCH_SIZE = 256
FEATURE_DIM = 2048
HIDDEN_DIM = 512
PROJECTION_DIM = 128

# ===== Fusion and stMIMS settings =====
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
DEC_CLUSTER_N = 20
PCA_N_COMPS = 200


def ensure_base_output_directories() -> None:
    """Create the output directories for this experiment."""

    os.makedirs(SAMPLE_RESULTS_DIR, exist_ok=True)
    os.makedirs(IMAGE_CROP_DIR, exist_ok=True)


def run_experiment(omiclip_path: str) -> None:
    execute_stmims_experiment(
        exp_id=1,
        omiclip_path=omiclip_path,
        sample_results_dir=SAMPLE_RESULTS_DIR,
        image_crop_dir=IMAGE_CROP_DIR,
        data_dir=DATA_DIR,
        sample_id=SAMPLE_ID,
        seed=SEED,
        simclr_device=DEVICE,
        simclr_pca_components=SIMCLR_PCA_COMPONENTS,
        temperature=TEMPERATURE,
        learning_rate=LEARNING_RATE,
        simclr_epochs=SIMCLR_EPOCHS,
        simclr_batch_size=SIMCLR_BATCH_SIZE,
        feature_dim=FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        projection_dim=PROJECTION_DIM,
        fusion_dim=FUSION_DIM,
        fusion_pca_dim=FUSION_PCA_DIM,
        fusion_epochs=FUSION_EPOCHS,
        fusion_lr=FUSION_LR,
        fusion_batch_size=FUSION_BATCH_SIZE,
        pca_n_comps=PCA_N_COMPS,
        conv_type=CONV_TYPE,
        linear_encoder_hidden=LINEAR_ENCODER_HIDDEN,
        linear_decoder_hidden=LINEAR_DECODER_HIDDEN,
        conv_hidden=CONV_HIDDEN,
        transformer_heads=TRANSFORMER_HEADS,
        transformer_beta=TRANSFORMER_BETA,
        p_drop=P_DROP,
        dec_cluster_n=DEC_CLUSTER_N,
        exp_dir_name=f"seed_{SEED}",
    )


def main() -> None:
    """Run the Visium workflow."""

    ensure_base_output_directories()

    print(f"SAMPLE_ID: {SAMPLE_ID}")
    print(f"Shared image crop dir: {IMAGE_CROP_DIR}")
    print(f"Experiment base dir: {SAMPLE_RESULTS_DIR}")
    print(f"Seed: {SEED}")

    omiclip_path = extract_omiclip_features(
        sample_results_dir=SAMPLE_RESULTS_DIR,
        image_crop_dir=IMAGE_CROP_DIR,
        data_dir=DATA_DIR,
        sample_id=SAMPLE_ID,
        model_path=OMICLIP_WEIGHTS,
        crop_size=CROP_SIZE,
        target_size=TARGET_SIZE,
        pca_components=OMICLIP_PCA_COMPONENTS,
    )
    run_experiment(omiclip_path)


if __name__ == "__main__":
    main()
