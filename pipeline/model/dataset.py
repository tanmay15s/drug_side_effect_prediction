"""
PyTorch Dataset for the SIDER side-effect prediction task.

Loads the scaffold-split CSV files and pre-computed biological context
feature vectors. Returns (smiles, bio_context_tensor, label_tensor) tuples.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SiderDataset(Dataset):
    """SIDER side-effect dataset.
    
    Args:
        csv_path: Path to a split CSV (train.csv / val.csv / test.csv).
        bio_context_vectors: Pre-computed bio feature matrix of shape
            ``(N, bio_dim)`` aligned with the CSV rows. If None, a zeros
            vector of dimension ``default_bio_dim`` is returned.
        default_bio_dim: Fallback bio context dimension when no vectors
            are provided (e.g. for MoLFormer-only ablation).
    """

    LABEL_PREFIX = "label_"

    def __init__(
        self,
        csv_path: str | Path,
        bio_context_vectors: np.ndarray | None = None,
        default_bio_dim: int = 352,
    ):
        self.df = pd.read_csv(csv_path)

        # ── SMILES ────────────────────────────────────────────────────────
        self.smiles: list[str] = self.df["smiles"].tolist()

        # ── Labels (27 binary columns) ────────────────────────────────────
        label_cols = [c for c in self.df.columns if c.startswith(self.LABEL_PREFIX)]
        label_cols.sort(key=lambda c: int(c.split("_")[1]))
        self.labels = torch.tensor(
            self.df[label_cols].values, dtype=torch.float32,
        )

        # ── Biological context ────────────────────────────────────────────
        if bio_context_vectors is not None:
            assert len(bio_context_vectors) == len(self.df), (
                f"Bio context length mismatch: {len(bio_context_vectors)} vs {len(self.df)}"
            )
            self.bio_context = torch.tensor(bio_context_vectors, dtype=torch.float32)
        else:
            self.bio_context = torch.zeros(len(self.df), default_bio_dim, dtype=torch.float32)

        # ── Target proteins  (for reference / logging) ────────────────────
        if "target_proteins" in self.df.columns:
            self.target_proteins: list[list[str]] = [
                tp.split(",") if isinstance(tp, str) and tp else []
                for tp in self.df["target_proteins"]
            ]
        else:
            self.target_proteins = [[] for _ in range(len(self.df))]

    # ──────────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor, torch.Tensor]:
        """Return (smiles_string, bio_context_tensor, label_tensor)."""
        return self.smiles[idx], self.bio_context[idx], self.labels[idx]

    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def collate_fn(
        batch: list[tuple[str, torch.Tensor, torch.Tensor]],
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Custom collate that keeps SMILES as a list of strings.
        
        Needed because the MolecularEncoder tokenises from raw strings.
        """
        smiles, bio, labels = zip(*batch)
        return list(smiles), torch.stack(bio), torch.stack(labels)

    # ── Convenience ───────────────────────────────────────────────────────

    @property
    def n_labels(self) -> int:
        return self.labels.shape[1]

    def label_frequencies(self) -> torch.Tensor:
        """Return per-class positive frequency in [0, 1]."""
        return self.labels.mean(dim=0)

    def pos_weight(self) -> torch.Tensor:
        """Compute per-class pos_weight = n_neg / n_pos for BCEWithLogitsLoss."""
        freq = self.label_frequencies()
        # Clamp to avoid division by zero
        freq = freq.clamp(min=1e-6, max=1 - 1e-6)
        return (1.0 - freq) / freq
