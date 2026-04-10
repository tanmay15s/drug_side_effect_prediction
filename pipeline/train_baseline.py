"""
Baseline Model: Morgan Fingerprint → MLP.

A simpler baseline for comparison against the MoLFormer + bio context
fusion model.  Uses 2048-bit ECFP4 Morgan fingerprints as input.

Same scaffold split, same loss function — this tells us how much
value MoLFormer + bio context adds over raw molecular fingerprints.

Usage:
    python -m pipeline.train_baseline --data-dir data/sider
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─── Fingerprint computation ─────────────────────────────────────────────────

def smiles_to_morgan(smiles: str, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    """Compute ECFP4 (Morgan radius=2) fingerprint."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.float32)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# ─── Dataset ──────────────────────────────────────────────────────────────────

class FingerprintDataset(Dataset):
    """Dataset that pre-computes Morgan fingerprints from SMILES."""

    def __init__(self, csv_path: str | Path, n_bits: int = 2048):
        df = pd.read_csv(csv_path)
        self.smiles = df["smiles"].tolist()

        # Fingerprints
        fps = np.stack([smiles_to_morgan(s, n_bits) for s in self.smiles])
        self.fingerprints = torch.tensor(fps, dtype=torch.float32)

        # Labels
        label_cols = sorted(
            [c for c in df.columns if c.startswith("label_")],
            key=lambda c: int(c.split("_")[1]),
        )
        self.labels = torch.tensor(df[label_cols].values, dtype=torch.float32)

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return self.fingerprints[idx], self.labels[idx]

    @property
    def n_labels(self):
        return self.labels.shape[1]

    def pos_weight(self) -> torch.Tensor:
        freq = self.labels.mean(dim=0).clamp(min=1e-6, max=1 - 1e-6)
        return (1.0 - freq) / freq


# ─── Baseline MLP ────────────────────────────────────────────────────────────

class BaselineMLP(nn.Module):
    """Simple 3-layer MLP for fingerprint-based prediction."""

    def __init__(self, input_dim: int = 2048, n_labels: int = 27):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_labels),
        )

    def forward(self, x):
        return self.net(x)


# ─── Training ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for fp, labels in loader:
        logits = model(fp.to(device))
        all_logits.append(logits.cpu())
        all_labels.append(labels)

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))

    aurocs = []
    for i in range(labels.shape[1]):
        if len(np.unique(labels[:, i])) < 2:
            continue
        aurocs.append(roc_auc_score(labels[:, i], probs[:, i]))
    return float(np.mean(aurocs)) if aurocs else 0.0


def main(args):
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    train_ds = FingerprintDataset(data_dir / "train.csv")
    val_ds = FingerprintDataset(data_dir / "val.csv")

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = BaselineMLP(n_labels=train_ds.n_labels).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=train_ds.pos_weight().to(device))
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auroc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for fp, labels in train_loader:
            fp, labels = fp.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(fp), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        val_auroc = evaluate(model, val_loader, device)

        logger.info(
            "Epoch %3d / %d  |  loss=%.4f  |  val_AUROC=%.4f",
            epoch, args.epochs, total_loss / len(train_loader), val_auroc,
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            patience_counter = 0
            ckpt_dir = Path(args.checkpoint_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_dir / "baseline_best.pt")
            logger.info("  ★ New best baseline (AUROC=%.4f)", val_auroc)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    logger.info("Baseline training complete. Best AUROC: %.4f", best_auroc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Morgan FP baseline")
    p.add_argument("--data-dir",       type=str, default=str(config.SIDER_DIR))
    p.add_argument("--checkpoint-dir", type=str, default=str(config.CHECKPOINT_DIR))
    p.add_argument("--epochs",         type=int, default=100)
    p.add_argument("--patience",       type=int, default=15)
    main(p.parse_args())
