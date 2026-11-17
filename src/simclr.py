"""SimCLR image feature extraction."""

import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


class Cutout:
    """Apply Cutout augmentation to an image."""

    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """Randomly mask local regions in the image."""

        if isinstance(img, torch.Tensor):
            h = img.size(1)
            w = img.size(2)
        else:
            h = img.shape[0]
            w = img.shape[1]

        mask = np.ones((h, w), np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1:y2, x1:x2] = 0.0

        if isinstance(img, torch.Tensor):
            mask = torch.from_numpy(mask).expand_as(img)
            return img * mask
        return img * mask[:, :, np.newaxis]


class SimCLRFeatureExtractor:
    """Extract image features with SimCLR."""

    def __init__(self, device: str = "cuda", pca_components: int = 50):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.pca_components = pca_components
        self.model = self.load_cnn_model()
        self.aug_transform = self.get_aug_transform()
        self.base_transform = self.get_base_transform()

    def load_cnn_model(self) -> nn.Module:
        """Load a pretrained ResNet-50 backbone without its final fully connected layer."""

        cnn_pretrained_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        cnn_pretrained_model.fc = nn.Identity()
        cnn_pretrained_model.eval()
        return cnn_pretrained_model.to(self.device)

    def get_base_transform(self):
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def get_aug_transform(self):
        """Create two augmented views."""

        return transforms.Compose(
            [
                Cutout(1),
                transforms.ToTensor(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def list_image_paths(self, image_dir: str) -> List[str]:
        manifest_path = os.path.join(image_dir, "crop_manifest.csv")
        if os.path.exists(manifest_path):
            manifest = pd.read_csv(manifest_path)
            if "path" not in manifest.columns:
                raise ValueError(f"crop_manifest.csv must contain a 'path' column: {manifest_path}")
            if "spot_index" in manifest.columns:
                manifest = manifest.sort_values("spot_index")
            image_paths = manifest["path"].astype(str).tolist()
            missing_paths = [path for path in image_paths if not os.path.exists(path)]
            if missing_paths:
                raise FileNotFoundError(
                    "Some image patches listed in crop_manifest.csv are missing. "
                    f"First missing path: {missing_paths[0]}"
                )
            if not image_paths:
                raise FileNotFoundError(f"No image patches listed in: {manifest_path}")
            return image_paths

        image_paths = [
            os.path.join(image_dir, file_name)
            for file_name in os.listdir(image_dir)
            if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        image_paths = sorted(image_paths)
        if not image_paths:
            raise FileNotFoundError(f"No image patches found in: {image_dir}")
        return image_paths

    def preprocess(self, image_array: np.ndarray) -> torch.Tensor:
        tensor = self.base_transform(image_array)
        return tensor.unsqueeze(0).to(self.device)

    def extract_single(self, image_tensor: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            feat = self.model(image_tensor)
        return feat.detach().cpu().numpy().ravel()

    def extract_features(self, image_dir: str) -> Dict[str, np.ndarray]:
        """Extract features from both augmented views."""

        image_paths = self.list_image_paths(image_dir)

        feature_df = pd.DataFrame()
        aug_feature_df1 = pd.DataFrame()
        aug_feature_df2 = pd.DataFrame()
        image_names = []

        with tqdm(total=len(image_paths), desc="Extracting features") as pbar:
            for img_path in image_paths:
                img_name = os.path.basename(img_path)
                image_names.append(img_name)

                spot_slice = Image.open(img_path).convert("RGB").resize((224, 224))
                spot_slice = np.asarray(spot_slice, dtype=np.float32) / 255.0

                tensor = self.preprocess(spot_slice)
                feature_df[img_name] = self.extract_single(tensor)

                aug_tensor1 = self.aug_transform(spot_slice).unsqueeze(0).to(self.device)
                aug_tensor2 = self.aug_transform(spot_slice).unsqueeze(0).to(self.device)
                aug_feature_df1[img_name] = self.extract_single(aug_tensor1)
                aug_feature_df2[img_name] = self.extract_single(aug_tensor2)
                pbar.update(1)

        original = feature_df.transpose().to_numpy(dtype=np.float32)
        aug1 = aug_feature_df1.transpose().to_numpy(dtype=np.float32)
        aug2 = aug_feature_df2.transpose().to_numpy(dtype=np.float32)

        pca_n = min(self.pca_components, original.shape[1], original.shape[0])
        pca = PCA(n_components=pca_n, random_state=0)
        original_pca = pca.fit_transform(original).astype(np.float32)

        return {
            "filenames": np.array(image_names),
            "original": original,
            "aug1": aug1,
            "aug2": aug2,
            "pca": original_pca,
        }


class SimCLRModel(nn.Module):
    """Feature-level SimCLR projection head."""

    def __init__(self, feature_dim: int = 2048, hidden_dim: int = 512, projection_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return F.normalize(z, dim=1)


class ContrastiveLoss(nn.Module):
    """NT-Xent contrastive loss for two views."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.size(0)
        if batch_size < 2:
            raise ValueError("Batch size must be at least 2 for contrastive learning.")

        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        z = torch.cat([z_i, z_j], dim=0)  # Concatenate features from both views into a [2B, D] matrix.
        similarity = torch.matmul(z, z.T) / self.temperature  # Compute all pairwise similarities in a [2B, 2B] matrix.

        logits_mask = torch.ones_like(similarity, dtype=torch.bool)
        logits_mask.fill_diagonal_(False)

        positive_mask = torch.zeros_like(similarity, dtype=torch.bool)
        positive_mask[:batch_size, batch_size:] = torch.eye(batch_size, dtype=torch.bool, device=z.device)
        positive_mask[batch_size:, :batch_size] = torch.eye(batch_size, dtype=torch.bool, device=z.device)

        positives = similarity[positive_mask].view(2 * batch_size, 1)
        negatives = similarity[logits_mask & ~positive_mask].view(2 * batch_size, -1)

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z.device)
        return F.cross_entropy(logits, labels)


class SimCLRTrainer:
    """Train the SimCLR projection head using features from augmented views."""

    def __init__(self, model, loss_fn, optimizer, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def train(self, features, epochs=100, batch_size=256):
        """Train the SimCLR projection head."""

        aug1 = torch.as_tensor(features["aug1"], dtype=torch.float32)
        aug2 = torch.as_tensor(features["aug2"], dtype=torch.float32)
        dataset = TensorDataset(aug1, aug2)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0.0
            progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
            for x_i, x_j in progress:
                x_i = x_i.to(self.device)
                x_j = x_j.to(self.device)

                self.optimizer.zero_grad()
                z_i = self.model(x_i)
                z_j = self.model(x_j)
                loss = self.loss_fn(z_i, z_j)
                loss.backward()
                self.optimizer.step()

                total_loss += float(loss.item())
                progress.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = total_loss / max(len(loader), 1)
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        return self.model
