"""
Evaluation Module.

Computes all metrics on the scaffold-split test set:
  - AUROC (macro + per-class)
  - AUPRC (macro)
  - F1 score (threshold=0.5)
  - Per-class breakdown

Also supports ablation comparisons: MoLFormer-only vs Bio-only vs Fused.

Usage:
    python -m pipeline.evaluate --data-dir data/sider --checkpoint data/checkpoints/best_model.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    classification_report,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.model.dataset import SiderDataset
from pipeline.model.side_effect_predictor import SideEffectPredictor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─── Collect predictions ─────────────────────────────────────────────────────

@torch.no_grad()
def predict_all(
    model: SideEffectPredictor,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Get probabilities and true labels from a DataLoader.
    
    Returns:
        (probs, labels) — both of shape (N, 27).
    """
    model.eval()
    all_logits, all_labels = [], []

    for smiles, bio, labels in loader:
        bio = bio.to(device)
        logits = model(smiles, bio)
        all_logits.append(logits.cpu())
        all_labels.append(labels)

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))

    return probs, labels


# ─── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    class_names: list[str] | None = None,
) -> dict:
    """Compute all evaluation metrics.
    
    Args:
        probs: Predicted probabilities (N, 27).
        labels: Ground-truth binary labels (N, 27).
        threshold: Decision threshold for hard predictions.
        class_names: Optional names for the 27 SOC classes.
    
    Returns:
        Dictionary with macro and per-class metrics.
    """
    n_classes = labels.shape[1]
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]

    # ── Per-class AUROC & AUPRC ───────────────────────────────────────────
    per_class_auroc = {}
    per_class_auprc = {}
    valid_aurocs = []
    valid_auprcs = []

    for i in range(n_classes):
        if len(np.unique(labels[:, i])) < 2:
            per_class_auroc[class_names[i]] = None
            per_class_auprc[class_names[i]] = None
            continue

        auc = roc_auc_score(labels[:, i], probs[:, i])
        ap = average_precision_score(labels[:, i], probs[:, i])
        per_class_auroc[class_names[i]] = round(auc, 4)
        per_class_auprc[class_names[i]] = round(ap, 4)
        valid_aurocs.append(auc)
        valid_auprcs.append(ap)

    # ── Macro metrics ─────────────────────────────────────────────────────
    macro_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else 0.0
    macro_auprc = float(np.mean(valid_auprcs)) if valid_auprcs else 0.0

    # ── Hard predictions ──────────────────────────────────────────────────
    preds = (probs >= threshold).astype(int)

    # Macro F1 (only over valid classes)
    valid_mask = np.array([
        len(np.unique(labels[:, i])) >= 2 for i in range(n_classes)
    ])
    if valid_mask.any():
        macro_f1 = f1_score(
            labels[:, valid_mask],
            preds[:, valid_mask],
            average="macro",
            zero_division=0,
        )
    else:
        macro_f1 = 0.0

    # ── Summary ───────────────────────────────────────────────────────────
    return {
        "macro_auroc": round(macro_auroc, 4),
        "macro_auprc": round(macro_auprc, 4),
        "macro_f1": round(float(macro_f1), 4),
        "n_test_samples": int(labels.shape[0]),
        "n_valid_classes": int(valid_mask.sum()),
        "threshold": threshold,
        "per_class_auroc": per_class_auroc,
        "per_class_auprc": per_class_auprc,
    }


def print_metrics(metrics: dict) -> None:
    """Pretty-print evaluation metrics."""
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Test samples:    {metrics['n_test_samples']}")
    print(f"  Valid classes:   {metrics['n_valid_classes']}")
    print(f"  Threshold:       {metrics['threshold']}")
    print("-" * 60)
    print(f"  Macro AUROC:     {metrics['macro_auroc']:.4f}")
    print(f"  Macro AUPRC:     {metrics['macro_auprc']:.4f}")
    print(f"  Macro F1:        {metrics['macro_f1']:.4f}")
    print("-" * 60)
    print("  Per-class AUROC:")
    for name, val in metrics["per_class_auroc"].items():
        bar = "█" * int((val or 0) * 30)
        val_str = f"{val:.4f}" if val is not None else "  N/A "
        print(f"    {name:55s}  {val_str}  {bar}")
    print("=" * 60)


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load data ─────────────────────────────────────────────────────────
    data_dir = Path(args.data_dir)
    bio_path = data_dir / "bio_context_test.npy"
    bio_test = np.load(bio_path) if bio_path.exists() else None
    bio_dim = bio_test.shape[1] if bio_test is not None else config.BIO_CONTEXT_DIM

    test_ds = SiderDataset(data_dir / "test.csv", bio_context_vectors=bio_test, default_bio_dim=bio_dim)
    test_loader = DataLoader(
        test_ds,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=SiderDataset.collate_fn,
        num_workers=0,
    )

    # ── Load model ────────────────────────────────────────────────────────
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_bio_dim = checkpoint.get("bio_context_dim", bio_dim)

    model = SideEffectPredictor(
        n_labels=test_ds.n_labels,
        bio_context_dim=ckpt_bio_dim,
        molformer_name=config.MOLFORMER_MODEL,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Loaded checkpoint from epoch %d (val_AUROC=%.4f)", checkpoint["epoch"], checkpoint["val_auroc"])

    # ── Evaluate ──────────────────────────────────────────────────────────
    probs, labels = predict_all(model, test_loader, device)
    metrics = compute_metrics(probs, labels, class_names=config.SOC_CLASSES)
    print_metrics(metrics)

    # ── Save results ──────────────────────────────────────────────────────
    if args.output:
        out_path = Path(args.output)
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Metrics saved to %s", out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate Side-Effect Predictor")
    p.add_argument("--data-dir",    type=str, default=str(config.SIDER_DIR))
    p.add_argument("--checkpoint",  type=str, default=str(config.CHECKPOINT_DIR / "best_model.pt"))
    p.add_argument("--output",      type=str, default=None, help="Save metrics JSON to this path")
    main(p.parse_args())
