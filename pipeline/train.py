"""
Training loop for the Side-Effect Predictor.

Optimised for Kaggle T4 (16 GB VRAM):
  - Mixed precision (torch.cuda.amp)
  - Differential learning rates (encoder 2e-5, head 1e-3)
  - BCEWithLogitsLoss with per-class pos_weight
  - Linear warmup + cosine decay scheduler
  - Early stopping on validation AUROC

Usage:
    python -m pipeline.train --data-dir data/sider --epochs 50
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.model.dataset import SiderDataset
from pipeline.model.side_effect_predictor import SideEffectPredictor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─── Reproducibility ─────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ─── Metric helpers ───────────────────────────────────────────────────────────

@torch.no_grad()
def compute_auroc(
    model: SideEffectPredictor,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute macro-averaged AUROC on a DataLoader."""
    model.eval()
    all_logits, all_labels = [], []

    for smiles, bio, labels in loader:
        bio = bio.to(device)
        logits = model(smiles, bio)
        all_logits.append(logits.cpu())
        all_labels.append(labels)

    all_logits = torch.cat(all_logits).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # Sigmoid to get probabilities
    probs = 1.0 / (1.0 + np.exp(-all_logits))

    # Per-class AUROC — skip classes with single-valued labels
    aurocs = []
    for i in range(all_labels.shape[1]):
        if len(np.unique(all_labels[:, i])) < 2:
            continue
        aurocs.append(roc_auc_score(all_labels[:, i], probs[:, i]))

    return float(np.mean(aurocs)) if aurocs else 0.0


# ─── Training step ───────────────────────────────────────────────────────────

def train_one_epoch(
    model: SideEffectPredictor,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for smiles, bio, labels in loader:
        bio = bio.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(smiles, bio)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(smiles, bio)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Data ──────────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)

    # Load pre-computed bio context vectors if available
    bio_path = data_dir / "bio_context_train.npy"
    bio_train = np.load(bio_path) if bio_path.exists() else None
    bio_val_path = data_dir / "bio_context_val.npy"
    bio_val = np.load(bio_val_path) if bio_val_path.exists() else None

    bio_dim = bio_train.shape[1] if bio_train is not None else config.BIO_CONTEXT_DIM

    train_ds = SiderDataset(data_dir / "train.csv", bio_context_vectors=bio_train, default_bio_dim=bio_dim)
    val_ds = SiderDataset(data_dir / "val.csv", bio_context_vectors=bio_val, default_bio_dim=bio_dim)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=SiderDataset.collate_fn,
        num_workers=0,   # MoLFormer tokenizer is not fork-safe
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=SiderDataset.collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = SideEffectPredictor(
        n_labels=train_ds.n_labels,
        bio_context_dim=bio_dim,
        molformer_name=config.MOLFORMER_MODEL,
    ).to(device)

    logger.info(
        "Model parameters: %.2f M",
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    # ── Loss (class-weighted) ─────────────────────────────────────────────
    pos_weight = train_ds.pos_weight().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ── Optimizer (differential LR) ───────────────────────────────────────
    param_groups = model.get_parameter_groups(
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
    )
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)

    # ── Scheduler ─────────────────────────────────────────────────────────
    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=[args.encoder_lr, args.head_lr, args.head_lr, args.head_lr],
        total_steps=total_steps,
        pct_start=min(args.warmup_steps / total_steps, 0.3),
        anneal_strategy="cos",
    )

    # ── Mixed precision ───────────────────────────────────────────────────
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ── Training loop ─────────────────────────────────────────────────────
    best_auroc = 0.0
    patience_counter = 0
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, use_amp,
        )
        val_auroc = compute_auroc(model, val_loader, device)

        elapsed = time.time() - t0
        logger.info(
            "Epoch %3d / %d  |  loss=%.4f  |  val_AUROC=%.4f  |  %.1f s",
            epoch, args.epochs, train_loss, val_auroc, elapsed,
        )

        # Checkpoint if improved
        if val_auroc > best_auroc:
            best_auroc = val_auroc
            patience_counter = 0
            ckpt_path = ckpt_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_auroc": val_auroc,
                "bio_context_dim": bio_dim,
            }, ckpt_path)
            logger.info("  ★ New best model saved (AUROC=%.4f)", val_auroc)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping at epoch %d (patience=%d)", epoch, args.patience)
                break

    logger.info("Training complete. Best validation AUROC: %.4f", best_auroc)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Side-Effect Predictor")
    p.add_argument("--data-dir",       type=str,   default=str(config.SIDER_DIR))
    p.add_argument("--checkpoint-dir", type=str,   default=str(config.CHECKPOINT_DIR))
    p.add_argument("--batch-size",     type=int,   default=config.TRAIN_BATCH_SIZE)
    p.add_argument("--eval-batch-size",type=int,   default=config.EVAL_BATCH_SIZE)
    p.add_argument("--epochs",         type=int,   default=config.MAX_EPOCHS)
    p.add_argument("--encoder-lr",     type=float, default=config.MOLFORMER_LR)
    p.add_argument("--head-lr",        type=float, default=config.FUSION_LR)
    p.add_argument("--weight-decay",   type=float, default=config.WEIGHT_DECAY)
    p.add_argument("--warmup-steps",   type=int,   default=config.WARMUP_STEPS)
    p.add_argument("--patience",       type=int,   default=config.EARLY_STOP_PATIENCE)
    p.add_argument("--amp",            action="store_true", default=config.USE_AMP)
    p.add_argument("--no-amp",         dest="amp", action="store_false")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
