"""Train and save gated image feature fusion."""

import os
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class GatedFusionAutoEncoder(nn.Module):
    """Fuse OmiCLIP and SimCLR features with a learnable gate."""

    def __init__(self, in_dim_omi: int, in_dim_sim: int, hidden_dim: int = 64):
        super().__init__()
        self.omi_proj = nn.Sequential(
            nn.Linear(in_dim_omi, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.sim_proj = nn.Sequential(
            nn.Linear(in_dim_sim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.omi_decoder = nn.Linear(hidden_dim, hidden_dim)
        self.sim_decoder = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x_omi: torch.Tensor, x_sim: torch.Tensor):
        h_omi = self.omi_proj(x_omi)
        h_sim = self.sim_proj(x_sim)
        alpha = self.gate(torch.cat([h_omi, h_sim], dim=1))
        fused = alpha * h_omi + (1.0 - alpha) * h_sim
        rec_omi = self.omi_decoder(fused)
        rec_sim = self.sim_decoder(fused)
        return fused, alpha, h_omi, h_sim, rec_omi, rec_sim


def load_feature_matrices(
    omiclip_path: str,
    simclr_path: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and standardize the two feature matrices."""

    omiclip_pack = torch.load(omiclip_path, map_location="cpu")
    simclr_pack = torch.load(simclr_path, map_location="cpu")

    x_omi = np.asarray(omiclip_pack["image_feat"], dtype=np.float32)
    x_sim = np.asarray(simclr_pack["image_feat"], dtype=np.float32)

    assert x_omi.shape[0] == x_sim.shape[0], "Spot counts do not match between OmiCLIP and SimCLR"

    x_omi = StandardScaler().fit_transform(x_omi)
    x_sim = StandardScaler().fit_transform(x_sim)
    return x_omi, x_sim


def build_fusion_loader(
    x_omi: np.ndarray,
    x_sim: np.ndarray,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.utils.data.DataLoader]:
    """Prepare tensors and a data loader for fusion training."""

    x_omi_tensor = torch.tensor(x_omi, dtype=torch.float32)
    x_sim_tensor = torch.tensor(x_sim, dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(x_omi_tensor, x_sim_tensor)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    return x_omi_tensor, x_sim_tensor, loader


def train_fusion_model(
    model: GatedFusionAutoEncoder,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> None:
    """Train the gated fusion model with its fusion loss."""

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_omi, batch_sim in loader:
            batch_omi = batch_omi.to(device)
            batch_sim = batch_sim.to(device)

            fused, alpha, h_omi, h_sim, rec_omi, rec_sim = model(batch_omi, batch_sim)

            loss_rec = F.mse_loss(rec_omi, h_omi) + F.mse_loss(rec_sim, h_sim)
            loss_balance = 0.01 * ((alpha.mean(dim=1) - 0.5) ** 2).mean()
            loss_consistency = 0.05 * F.mse_loss(h_omi, h_sim)
            loss = loss_rec + loss_balance + loss_consistency

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())

        if (epoch + 1) % 50 == 0:
            print(
                f"Fusion epoch {epoch + 1}/{epochs}, "
                f"loss={epoch_loss / max(len(loader), 1):.6f}"
            )


def project_fused_features(
    fused_raw: np.ndarray,
    seed: int,
    pca_dim: int,
) -> np.ndarray:
    """Apply PCA to the fused features."""

    pca = PCA(
        n_components=min(pca_dim, fused_raw.shape[1], fused_raw.shape[0]),
        random_state=seed,
    )
    return pca.fit_transform(fused_raw).astype(np.float32)


def save_fusion_features(
    sample_id: str,
    exp_results_dir: str,
    fused_raw: np.ndarray,
    fused_pca: np.ndarray,
    gate_values: np.ndarray,
) -> str:
    """Save fused features and gate weights."""

    fusion_save = os.path.join(exp_results_dir, f"{sample_id}_gated_fusion_features.pt")
    torch.save(
        {
            "fused_raw": fused_raw,
            "fused_pca": fused_pca,
            "gate": gate_values,
        },
        fusion_save,
    )

    print(f"Fused raw shape: {fused_raw.shape}")
    print(f"Fused PCA shape: {fused_pca.shape}")
    print(f"Average gate value: {gate_values.mean():.4f}")
    print(f"Saved fused features to: {fusion_save}")
    return fusion_save


def generate_fused_features(
    omiclip_path: str,
    simclr_path: str,
    exp_results_dir: str,
    sample_id: str,
    seed: int,
    hidden_dim: int = 64,
    pca_dim: int = 50,
    epochs: int = 300,
    learning_rate: float = 1e-3,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train gated fusion and return both full and PCA-reduced features."""

    x_omi, x_sim = load_feature_matrices(omiclip_path, simclr_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GatedFusionAutoEncoder(
        x_omi.shape[1],
        x_sim.shape[1],
        hidden_dim=hidden_dim,
    ).to(device)

    x_omi_tensor, x_sim_tensor, loader = build_fusion_loader(
        x_omi,
        x_sim,
        batch_size=batch_size,
    )
    train_fusion_model(
        model,
        loader,
        device=device,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    model.eval()
    with torch.no_grad():
        fused, gate_values, _, _, _, _ = model(
            x_omi_tensor.to(device),
            x_sim_tensor.to(device),
        )

    fused_raw = fused.cpu().numpy().astype(np.float32)
    gate_np = gate_values.cpu().numpy().astype(np.float32)
    fused_pca = project_fused_features(fused_raw, seed=seed, pca_dim=pca_dim)

    save_fusion_features(
        sample_id=sample_id,
        exp_results_dir=exp_results_dir,
        fused_raw=fused_raw,
        fused_pca=fused_pca,
        gate_values=gate_np,
    )
    return fused_raw, fused_pca