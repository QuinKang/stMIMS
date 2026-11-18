<h1 align="center">stMIMS</h1>

## 1. Introduction

### 1.1 Brief Description

stMIMS integrates histological images and spatial gene expression profiles through **multi-level self-supervision** with **pretrained visual priors**. A dual-branch image module combines OmiCLIP representations with features learned from the target slice through SimCLR. Gated fusion is trained through reconstruction to integrate the two image representations. The fused features, gene expression, and spatial coordinates jointly guide neighborhood-based expression enhancement. A graph encoder then learns a **unified representation** by reconstructing the enhanced expression matrix and spatial graph, while deep embedded clustering further refines the latent representation. Evaluated on diverse tissue datasets from different ST platforms, stMIMS supports spatial domain identification and downstream analyses, including UMAP and PAGA visualization, marker gene analysis, and differential expression analysis.

### 1.2 Framework Overview

<p align="center">
  <img src="img/Figure1.png" alt="Overview of stMIMS" width="100%">
</p>

<p align="center"><strong>Figure 1. Overview of stMIMS.</strong></p>

## 2. Tutorial

### 2.1 Install

```bash
conda create -n stMIMS python=3.10.19
conda activate stMIMS
git clone https://github.com/QuinKang/stMIMS.git
cd stMIMS
pip install -r requirements.txt
```

### 2.2 Data Description

stMIMS takes a gene expression matrix, spatial coordinates, and a histological image from the same tissue section. The datasets used in this study can be downloaded from the following sources.

| Dataset | Platform | Description | Data directory | Download source |
| :--- | :---: | :--- | :--- | :--- |
| **DLPFC** | 10x Visium | Twelve human dorsolateral prefrontal cortex sections with cortical layer and white matter annotations. | `data/DLPFC/<sample_id>/` | [spatialLIBD](https://spatial.libd.org/spatialLIBD/), [HumanPilot data downloads](https://github.com/LieberInstitute/HumanPilot#raw-data), and [Space Ranger spatial files](https://github.com/LieberInstitute/HumanPilot/tree/master/10X) |
| **Human breast cancer (BRCA)** | 10x Visium | Human Breast Cancer Block A Section 1, containing in situ and invasive carcinoma regions. | `data/BRCA/` | [10x Genomics](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-0-0) |
| **Mouse Brain Anterior** | 10x Visium | A sagittal anterior brain section from a C57BL/6 mouse. | `data/Mouse_Brain_Anterior/` | [10x Genomics](https://www.10xgenomics.com/datasets/mouse-brain-serial-section-1-sagittal-anterior-1-standard-1-0-0) |
| **Mouse Olfactory Bulb** | Stereo-seq | Mouse olfactory bulb tissue with layered anatomical structure. | `data/stereo-seq/Mouse_Olfactory/` | [SEDR analysis data](https://github.com/JinmiaoChenLab/SEDR_analyses/tree/master/data), including [Stero-seq.tar.gz](https://github.com/JinmiaoChenLab/SEDR_analyses/blob/master/data/Stero-seq.tar.gz) |

### 2.3 Foundation Model Weights

Download the OmiCLIP weights from [Loki on Hugging Face](https://huggingface.co/WangGuangyuLab/Loki), save `checkpoint.pt` in `checkpoints/`, and set `OMICLIP_WEIGHTS` to the checkpoint file path in the analysis script.

The SimCLR branch uses an ImageNet-pretrained ResNet-50. Its weights are downloaded through torchvision on first use and cached for later runs.

### 2.4 Visium Data Analysis

The example uses DLPFC section `151673`. Prepare the sample directory as follows.

```text
data/DLPFC/151673/
├── filtered_feature_bc_matrix.h5
├── truth.txt
└── spatial/
    ├── tissue_positions_list.csv
    ├── scalefactors_json.json
    ├── tissue_hires_image.png
    └── tissue_lowres_image.png
```

`truth.txt` provides reference labels for evaluation and the final domain count.

Edit the following settings at the top of `run_visium.py`, then run the script.

Training epochs, batch sizes, and PCA dimensions are also set at the top of both analysis scripts.

```python
DATA_DIR = str(PROJECT_ROOT / "data" / "DLPFC")
SAMPLE_ID = "151673"
OMICLIP_WEIGHTS = str(PROJECT_ROOT / "checkpoints" / "checkpoint.pt")
GLOBAL_RESULTS_DIR = str(PROJECT_ROOT / "Results")
BASE_RESULTS_DIR = os.path.join(GLOBAL_RESULTS_DIR, "DLPFC")
SEED = 42
```

- **`DATA_DIR`**: Path to the directory containing the sample folders. The script reads each sample from `DATA_DIR/SAMPLE_ID/`; the default is `data/DLPFC/151673/` under the project directory.
- **`SAMPLE_ID`**: Sample folder name, also used as the prefix of output filenames.
- **`OMICLIP_WEIGHTS`**: Path to the OmiCLIP weight file, including the filename `checkpoint.pt`.
- **`GLOBAL_RESULTS_DIR`**: Directory for storing analysis outputs and cropped image patches.
- **`BASE_RESULTS_DIR`**: Dataset output directory, set to `GLOBAL_RESULTS_DIR/DLPFC/` by default. Experiment results are saved under `BASE_RESULTS_DIR/SAMPLE_ID/seed_<SEED>/`.
- **`SEED`**: Random seed for the experiment, set to `42` by default.

```bash
python run_visium.py
```

Running the script saves the results to `Results/DLPFC/151673/seed_42/`.

The number of domains is determined from `truth.txt` and used to select the Leiden resolution. Cluster labels are then refined by voting among spatial neighbors. To analyze a sample without reference labels, set the domain count and update the evaluation step in `src/main.py`.

### 2.5 Stereo-seq Data Analysis

The example uses the mouse olfactory bulb sample `Mouse_Olfactory`.

```text
data/stereo-seq/Mouse_Olfactory/
├── filtered_feature_bc_matrix.h5ad
└── spatial/
    ├── tissue_positions_list.csv
    └── crop.png
```

`tissue_positions_list.csv` stores the spatial coordinates extracted from `filtered_feature_bc_matrix.h5ad`. The file format is shown below.

The first column is the exported row index; `barcode` identifies each spot, and `pxl_row_in_fullres` and `pxl_col_in_fullres` store its y and x coordinates. The `in_tissue`, `array_row`, and `array_col` columns are all set to `1` in this file.

```csv
,barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
0,1,1,1,1,12555.007832898173,6307.537859007833
1,2,1,1,1,12623.666666666666,6297.166666666667
```

Edit these settings in `run_stereo-seq.py`, then run the script.

```python
SAMPLE_ID = "Mouse_Olfactory"
SEED = 42
DATA_ROOT = PROJECT_ROOT / "data" / "stereo-seq"
H5AD_PATH = SAMPLE_DIR / "filtered_feature_bc_matrix.h5ad"
POSITION_PATH = SAMPLE_DIR / "spatial" / "tissue_positions_list.csv"
IMAGE_PATH = SAMPLE_DIR / "spatial" / "crop.png"
OMICLIP_WEIGHTS = PROJECT_ROOT / "checkpoints" / "checkpoint.pt"
RESULTS_ROOT = PROJECT_ROOT / "Results"
N_DOMAINS = 7
DEC_CLUSTER_N = 7
```

- Set **`DATA_ROOT`** to the parent directory of the sample folder, or specify the three input files individually using `Path("/path/to/file")`.
- Set **`OMICLIP_WEIGHTS`** to the checkpoint file and **`RESULTS_ROOT`** to the output root.
- Set **`SEED`** to the random seed and **`N_DOMAINS`** to the final target domain count. **`DEC_CLUSTER_N`** controls the DEC head during training.

```bash
python run_stereo-seq.py
```

Running `python run_stereo-seq.py` saves the results to `Results/stereo-seq/Mouse_Olfactory/seed_42/`.

Leiden clustering uses a resolution that gives `N_DOMAINS` domains. Spatial voting then refines the labels, with the original labels retained if refinement changes the domain count. SC and DB are computed from the final labels and unified representation.

### 2.6 Output Files

Each experiment produces the following files, with `<sample_id>` replaced by `SAMPLE_ID`.

```text
seed_<SEED>/
├── <sample_id>_simclr_raw_features.pt
├── <sample_id>_gated_fusion_features.pt
├── <sample_id>_stmims_embed.pt
├── <sample_id>_domain_labels.csv
└── <sample_id>_domains.svg
```

| File | Contents |
| :--- | :--- |
| `*_simclr_raw_features.pt` | SimCLR image representations and raw ResNet features. |
| `*_gated_fusion_features.pt` | Fused image representations and gate values. |
| **`*_stmims_embed.pt`** | **Unified representations in `stmims_embed`, with a default shape of number of spots × 64.** |
| `*_domain_labels.csv` | Spot barcodes and final labels in `stMIMS_refine_domain`. |
| `*_domains.svg` | Spatial distribution of the identified domains. |

Visium also saves `*_metrics.csv` with ARI, NMI, Purity, and Homogeneity.

Stereo-seq additionally saves the following files.

| File | Contents |
| :--- | :--- |
| `*_domains_on_tissue.svg` | Domain labels overlaid on the tissue image. |
| `*_unsupervised_metrics.csv` | SC and DB. Higher SC and lower DB indicate stronger cluster separation. |
| `*_domain_counts.csv` | Number of spots in each domain. |
| `*_clustering_details.json` | Selected Leiden resolution, search records, and refinement settings. |
| `*_stmims_result.h5ad` | Expression data, representations, labels, coordinates, and graph information. |

The sample output directory also contains `*_omiclip_raw_features.pt`. Image patches and `crop_manifest.csv` are saved under `Results/Image_crop/<sample_id>/`.

Stereo-seq saves coordinate registration plots and metadata as `*_coordinate_registration.svg` and `*_coordinate_registration.json` in the sample output directory.
