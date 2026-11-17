#!/usr/bin/env python
"""Image patch cropping and OmiCLIP feature extraction."""

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from tqdm import tqdm

from .utils import encode_omiclip_images, load_omiclip_model


def normalize_histology_image(image: np.ndarray) -> np.ndarray:
    """Convert the histology image to uint8."""

    if image.dtype == np.float32 or image.dtype == np.float64:
        if image.max() <= 1.0:
            return (image * 255).astype(np.uint8)
        return image.astype(np.uint8)
    return image


class ImageFeatureExtractor:
    """Extract morphological features from image patches with OmiCLIP."""

    def __init__(
        self,
        adata,
        pca_components=50,
        Type="OmiCLIP",
        model_path=None,
        verbose=False,
        seeds=88,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.adata = adata
        self.pca_components = pca_components
        self.verbose = verbose
        self.seeds = seeds
        self.Type = Type
        self.model_path = model_path

        self.model = None
        self.preprocess = None
        self.tokenizer = None

    def validate_model_config(self) -> None:
        if self.Type != "OmiCLIP":
            raise ValueError(
                f"Unsupported Type: {self.Type}. This version supports 'OmiCLIP' only."
            )
        if not self.model_path:
            raise ValueError("model_path (checkpoint.pt) is required for OmiCLIP.")

    def list_patch_paths(self):
        """Read patch paths from adata.obs."""

        if "slices_path" not in self.adata.obs:
            raise ValueError("Please run image_crop() first to generate spot images")
        return [str(path) for path in self.adata.obs["slices_path"].tolist()]

    def project_pca_features(self, features_np: np.ndarray) -> np.ndarray:
        """Apply PCA to the image features."""

        n_comp = min(self.pca_components, features_np.shape[1])
        pca = PCA(n_components=n_comp, random_state=self.seeds)
        return pca.fit_transform(features_np)

    def load_model(self):
        """Load OmiCLIP weights and preprocessing transforms."""

        self.validate_model_config()

        if self.verbose:
            print(f"Loading OmiCLIP model from {self.model_path} on {self.device}...")

        self.model, self.preprocess, self.tokenizer = load_omiclip_model(
            self.model_path,
            self.device,
        )
        self.model.eval()

    def extract_image_feat(self):
        """Extract image features and store them in adata.obsm."""

        if self.model is None:
            self.load_model()

        patch_paths = self.list_patch_paths()

        if self.verbose:
            print(f"Extracting features for {len(patch_paths)} images using OmiCLIP...")

        image_embeddings = encode_omiclip_images(
            self.model,
            self.preprocess,
            patch_paths,
            self.device,
        )
        features_np = image_embeddings.cpu().numpy()

        self.adata.obsm["image_feat"] = features_np
        self.adata.obsm["image_feat_pca"] = self.project_pca_features(features_np)

        if self.verbose:
            print(f"Image features (shape={features_np.shape}) added to adata.obsm['image_feat']")
            print(
                "PCA-reduced features "
                f"(shape={self.adata.obsm['image_feat_pca'].shape}) "
                "added to adata.obsm['image_feat_pca']"
            )

        return self.adata


def image_crop(
    adata,
    save_path,
    library_id=None,
    crop_size=50,
    target_size=224,
    verbose=False,
    *,
    image_mode=None,
    compact_manifest=False,
):
    """Crop one histology patch per spot."""

    if library_id is None:
        library_id = list(adata.uns["spatial"].keys())[0]

    image = adata.uns["spatial"][library_id]["images"][adata.uns["spatial"][library_id]["use_quality"]]
    image = normalize_histology_image(image)
    img_pillow = Image.fromarray(image)
    if image_mode is not None:
        img_pillow = img_pillow.convert(image_mode)

    output_dir = Path(save_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_patch in output_dir.glob("*.png"):
        stale_patch.unlink()
    manifest_path = output_dir / "crop_manifest.csv"
    if manifest_path.exists():
        manifest_path.unlink()

    tile_names = []
    manifest_rows = []
    obs_indices = adata.obs.index

    with tqdm(
        total=len(adata),
        desc="Cropping spot images",
        bar_format="{l_bar}{bar} [ time left: {remaining} ]",
        ncols=80,
        dynamic_ncols=True,
    ) as pbar:
        for spot_number, idx in enumerate(obs_indices):
            imagerow = adata.obs.loc[idx, "imagerow"]
            imagecol = adata.obs.loc[idx, "imagecol"]

            left = imagecol - crop_size / 2
            upper = imagerow - crop_size / 2
            right = imagecol + crop_size / 2
            lower = imagerow + crop_size / 2

            tile = img_pillow.crop((left, upper, right, lower))
            tile = tile.resize((target_size, target_size), Image.Resampling.LANCZOS)

            safe_spot_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(idx))
            tile_name = f"{spot_number:06d}_{safe_spot_id}.png"
            out_path = output_dir / tile_name
            tile.save(out_path, "PNG")
            resolved_path = str(out_path.resolve())
            tile_names.append(resolved_path)
            manifest_rows.append(
                {
                    "spot_index": spot_number,
                    "spot_id": str(idx),
                    "path": resolved_path,
                    "imagecol": imagecol,
                    "imagerow": imagerow,
                    "crop_size": crop_size,
                    "target_size": target_size,
                }
            )

            pbar.update(1)

    adata.obs["slices_path"] = tile_names
    import pandas as pd

    manifest = pd.DataFrame(manifest_rows)
    if compact_manifest and manifest_rows:
        manifest = manifest[["spot_id", "path", "imagecol", "imagerow"]]
    manifest.to_csv(manifest_path, index=False)

    if verbose:
        print("Spot image paths added to adata.obs['slices_path']")
        print(f"Spot image manifest saved to: {manifest_path}")

    return adata
