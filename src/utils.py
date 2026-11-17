#!/usr/bin/env python

import os
import random
from typing import Callable, List, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn.functional as F
from anndata import AnnData
from PIL import Image


def create_background_image(
    max_size: int,
    background_color: str,
    mode: str,
    black_color,
    white_color,
):

    color = black_color if background_color == "black" else white_color
    return np.array(Image.new(mode, (max_size, max_size), color))


def init_spatial_metadata(
    adata: AnnData,
    library_id: str,
    quality: str,
    image_array: np.ndarray,
    scale: float,
    spot_diameter_fullres: float,
) -> None:

    adata.uns["spatial"] = {
        library_id: {
            "images": {quality: image_array},
            "use_quality": quality,
            "scalefactors": {
                "tissue_" + quality + "_scalef": scale,
                "spot_diameter_fullres": spot_diameter_fullres,
            },
        }
    }


def read_10X_Visium(
    path,
    genome=None,
    count_file="filtered_feature_bc_matrix.h5",
    library_id=None,
    load_images=True,
    quality="hires",
    image_path=None,
):
    """Load Visium data."""

    adata = sc.read_visium(
        path,
        genome=genome,
        count_file=count_file,
        library_id=library_id,
        load_images=load_images,
    )
    adata.var_names_make_unique()
    if library_id is None:
        library_id = list(adata.uns["spatial"].keys())[0]
    if quality == "fulres":
        image_coor = adata.obsm["spatial"]
        img = plt.imread(image_path, 0)
        adata.uns["spatial"][library_id]["images"]["fulres"] = img
    else:
        scale = adata.uns["spatial"][library_id]["scalefactors"]["tissue_" + quality + "_scalef"]
        image_coor = adata.obsm["spatial"] * scale
    adata.obs["imagecol"] = image_coor[:, 0]
    adata.obs["imagerow"] = image_coor[:, 1]
    adata.uns["spatial"][library_id]["use_quality"] = quality
    return adata


def read_SlideSeq(
    path,
    library_id=None,
    scale=None,
    quality="hires",
    spot_diameter_fullres=50,
    background_color="white",
):
    """Load Slide-seq data."""

    count = pd.read_csv(os.path.join(path, "count_matrix.count"))
    meta = pd.read_csv(os.path.join(path, "spatial.idx"))

    adata = AnnData(count.iloc[:, 1:].set_index("gene").T)
    adata.var["ENSEMBL"] = count["ENSEMBL"].values
    adata.obs["index"] = meta["index"].values

    if scale is None:
        max_coor = np.max(meta[["x", "y"]].values)
        scale = 2000 / max_coor

    adata.obs["imagecol"] = meta["x"].values * scale
    adata.obs["imagerow"] = meta["y"].values * scale

    max_size = np.max([adata.obs["imagecol"].max(), adata.obs["imagerow"].max()])
    max_size = int(max_size + 0.1 * max_size)
    image_array = create_background_image(
        max_size,
        background_color,
        mode="RGBA",
        black_color=(0, 0, 0, 0),
        white_color=(255, 255, 255, 255),
    )

    if library_id is None:
        library_id = "Slide-seq"

    init_spatial_metadata(
        adata,
        library_id,
        quality,
        image_array,
        scale,
        spot_diameter_fullres,
    )
    adata.obsm["spatial"] = meta[["x", "y"]].values
    return adata


def read_merfish(
    path,
    library_id=None,
    scale=None,
    quality="hires",
    spot_diameter_fullres=50,
    background_color="white",
):
    """Load MERFISH data."""

    counts = sc.read_csv(os.path.join(path, "counts.csv")).transpose()
    locations = pd.read_excel(os.path.join(path, "spatial.xlsx"), index_col=0)
    if locations.min().min() < 0:
        locations = locations + np.abs(locations.min().min()) + 100
    adata = counts[locations.index, :]
    adata.obsm["spatial"] = locations.to_numpy()

    if scale is None:
        max_coor = np.max(adata.obsm["spatial"])
        scale = 2000 / max_coor

    adata.obs["imagecol"] = adata.obsm["spatial"][:, 0] * scale
    adata.obs["imagerow"] = adata.obsm["spatial"][:, 1] * scale

    max_size = np.max([adata.obs["imagecol"].max(), adata.obs["imagerow"].max()])
    max_size = int(max_size + 0.1 * max_size)
    image_array = create_background_image(
        max_size,
        background_color,
        mode="RGB",
        black_color=(0, 0, 0, 0),
        white_color=(255, 255, 255, 255),
    )

    if library_id is None:
        library_id = "MERSEQ"

    init_spatial_metadata(
        adata,
        library_id,
        quality,
        image_array,
        scale,
        spot_diameter_fullres,
    )
    return adata


def read_seqfish(
    path,
    library_id=None,
    scale=1.0,
    quality="hires",
    field=0,
    spot_diameter_fullres=50,
    background_color="white",
):
    """Load seqFISH data."""

    count = pd.read_table(os.path.join(path, "counts.matrix"), header=None)
    spatial = pd.read_table(os.path.join(path, "spatial.csv"), index_col=False)

    count = count.T
    count.columns = count.iloc[0]
    count = count.drop(count.index[0]).reset_index(drop=True)
    count = count[count["Field_of_View"] == field].drop(count.columns[[0, 1]], axis=1)
    spatial = spatial[spatial["Field_of_View"] == field]

    adata = AnnData(count)

    if scale is None:
        max_coor = np.max(spatial[["X", "Y"]])
        scale = 2000 / max_coor

    adata.obs["imagecol"] = spatial["X"].values * scale
    adata.obs["imagerow"] = spatial["Y"].values * scale
    adata.obsm["spatial"] = spatial[["X", "Y"]].values

    max_size = np.max([adata.obs["imagecol"].max(), adata.obs["imagerow"].max()])
    max_size = int(max_size + 0.1 * max_size)
    image_array = create_background_image(
        max_size,
        background_color,
        mode="RGBA",
        black_color=(0, 0, 0, 0),
        white_color=(255, 255, 255, 255),
    )

    if library_id is None:
        library_id = "SeqFish"

    init_spatial_metadata(
        adata,
        library_id,
        quality,
        image_array,
        scale,
        spot_diameter_fullres,
    )
    return adata


def read_stereoSeq(
    path,
    bin_size=100,
    is_sparse=True,
    library_id=None,
    scale=None,
    quality="hires",
    spot_diameter_fullres=1,
    background_color="white",
):
    """Load Stereo-seq data."""

    from scipy import sparse

    count = pd.read_csv(os.path.join(path, "count.txt"), sep="\t", comment="#", header=0)
    count.dropna(inplace=True)
    if "MIDCounts" in count.columns:
        count.rename(columns={"MIDCounts": "UMICount"}, inplace=True)
    count["x1"] = (count["x"] / bin_size).astype(np.int32)
    count["y1"] = (count["y"] / bin_size).astype(np.int32)
    count["pos"] = count["x1"].astype(str) + "-" + count["y1"].astype(str)
    bin_data = count.groupby(["pos", "geneID"])["UMICount"].sum()
    cells = set(x[0] for x in bin_data.index)
    genes = set(x[1] for x in bin_data.index)
    cellsdic = dict(zip(cells, range(0, len(cells))))
    genesdic = dict(zip(genes, range(0, len(genes))))
    rows = [cellsdic[x[0]] for x in bin_data.index]
    cols = [genesdic[x[1]] for x in bin_data.index]
    exp_matrix = (
        sparse.csr_matrix((bin_data.values, (rows, cols)))
        if is_sparse
        else sparse.csr_matrix((bin_data.values, (rows, cols))).toarray()
    )
    obs = pd.DataFrame(index=cells)
    var = pd.DataFrame(index=genes)
    adata = AnnData(X=exp_matrix, obs=obs, var=var)
    pos = np.array(list(adata.obs.index.str.split("-", expand=True)), dtype=np.int)
    adata.obsm["spatial"] = pos

    if scale is None:
        max_coor = np.max(adata.obsm["spatial"])
        scale = 20 / max_coor

    adata.obs["imagecol"] = adata.obsm["spatial"][:, 0] * scale
    adata.obs["imagerow"] = adata.obsm["spatial"][:, 1] * scale

    max_size = np.max([adata.obs["imagecol"].max(), adata.obs["imagerow"].max()])
    max_size = int(max_size + 0.1 * max_size)
    image_array = create_background_image(
        max_size,
        background_color,
        mode="RGB",
        black_color=(0, 0, 0, 0),
        white_color=(255, 255, 255, 255),
    )

    if library_id is None:
        library_id = "StereoSeq"

    init_spatial_metadata(
        adata,
        library_id,
        quality,
        image_array,
        scale,
        spot_diameter_fullres,
    )
    return adata


def refine(
    sample_id,
    pred,
    dis,
    shape="hexagon",
):
    """Refine cluster labels by voting among spatial neighbors."""

    refined_pred = []
    pred = pd.DataFrame({"pred": pred}, index=sample_id)
    dis_df = pd.DataFrame(dis, index=sample_id, columns=sample_id)
    if shape == "hexagon":
        num_nbs = 6
    elif shape == "square":
        num_nbs = 4
    else:
        print("Shape not recongized, shape='hexagon' for Visium data, 'square' for ST data.")
    for index in sample_id:
        dis_tmp = dis_df.loc[index, :].sort_values()
        nbs = dis_tmp[0 : num_nbs + 1]
        nbs_pred = pred.loc[nbs.index, "pred"]
        self_pred = pred.loc[index, "pred"]
        v_c = nbs_pred.value_counts()
        if (v_c.loc[self_pred] < num_nbs / 2) and (np.max(v_c) > num_nbs / 2):
            refined_pred.append(v_c.idxmax())
        else:
            refined_pred.append(self_pred)
    return refined_pred


def seed_everything(seed=1029):
    """Set random seeds."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_omiclip_model(
    model_path: str,
    device: Union[str, torch.device],
) -> Tuple[torch.nn.Module, Callable, Callable]:
    """Load the pretrained OmiCLIP model."""

    from open_clip import create_model_from_pretrained, get_tokenizer

    model, preprocess = create_model_from_pretrained(
        "coca_ViT-L-14",
        device=device,
        pretrained=model_path,
    )
    tokenizer = get_tokenizer("coca_ViT-L-14")
    model.to(device).eval()
    return model, preprocess, tokenizer


def encode_omiclip_images(
    model: torch.nn.Module,
    preprocess: Callable,
    image_paths: List[str],
    device: Union[str, torch.device],
) -> torch.Tensor:
    """Encode image batches into L2-normalized features."""

    image_embeddings = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            image_input = torch.stack([preprocess(image)]).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)

        image_embeddings.append(image_features)

    image_embeddings = torch.cat(image_embeddings, dim=0)
    return F.normalize(image_embeddings, p=2, dim=-1)