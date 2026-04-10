"""
Novel Drug Side-Effect Prediction — Inference Script.

End-to-end prediction for a novel drug given its SMILES string and
(optionally) known protein targets.

Usage examples:
    # Aspirin — with known targets
    python -m pipeline.predict \\
        --smiles "CC(=O)Oc1ccccc1C(=O)O" \\
        --targets PTGS1 PTGS2

    # Novel drug — SMILES only (bio context defaults to zeros)
    python -m pipeline.predict \\
        --smiles "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(N)(=O)=O)C(F)(F)F"

    # With SPOKE live enrichment
    python -m pipeline.predict \\
        --smiles "CC(=O)Oc1ccccc1C(=O)O" \\
        --use-spoke
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.model.side_effect_predictor import SideEffectPredictor
from pipeline.spoke_client import SpokeClient
from pipeline.features.biological_context import BiologicalContextExtractor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[SideEffectPredictor, int]:
    """Load a trained model from checkpoint.
    
    Returns:
        (model, bio_context_dim)
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    bio_dim = ckpt.get("bio_context_dim", config.BIO_CONTEXT_DIM)

    model = SideEffectPredictor(
        n_labels=config.N_SIDE_EFFECT_CLASSES,
        bio_context_dim=bio_dim,
        molformer_name=config.MOLFORMER_MODEL,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info("Loaded model from %s (epoch=%d, val_AUROC=%.4f)", checkpoint_path, ckpt["epoch"], ckpt["val_auroc"])
    return model, bio_dim


def build_bio_context(
    target_genes: list[str],
    bio_dim: int,
    use_spoke: bool = False,
    vocab_path: Path | None = None,
) -> np.ndarray:
    """Build biological context vector for given targets.
    
    Args:
        target_genes: List of gene/protein names.
        bio_dim: Expected dimension of the bio context vector.
        use_spoke: If True, query SPOKE API live. If False, return zeros.
        vocab_path: Path to saved vocabularies (from training).
    
    Returns:
        1-D array of shape (bio_dim,).
    """
    if not target_genes or not use_spoke:
        return np.zeros(bio_dim, dtype=np.float32)

    spoke = SpokeClient(
        base_url=config.SPOKE_BASE_URL,
        rate_limit=config.SPOKE_RATE_LIMIT,
        cache_path=config.SPOKE_CACHE_PATH,
        timeout=config.SPOKE_TIMEOUT,
    )
    extractor = BiologicalContextExtractor(spoke)

    if vocab_path and vocab_path.exists():
        extractor.load(vocab_path)
    else:
        logger.warning("No vocabulary file found — bio context may have wrong dimension")
        # Build a minimal vocabulary from the given targets
        extractor.build_vocabularies([target_genes])

    vec = extractor.extract(target_genes)

    # Pad or truncate to expected bio_dim
    if len(vec) < bio_dim:
        vec = np.pad(vec, (0, bio_dim - len(vec)))
    elif len(vec) > bio_dim:
        vec = vec[:bio_dim]

    return vec.astype(np.float32)


@torch.no_grad()
def predict(
    model: SideEffectPredictor,
    smiles: str,
    bio_context: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Run inference for a single drug.
    
    Returns:
        Dictionary mapping SOC class name → predicted probability.
    """
    bio_tensor = torch.tensor(bio_context, dtype=torch.float32).unsqueeze(0).to(device)
    logits = model([smiles], bio_tensor)  # (1, 27)
    probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    results = {}
    for i, prob in enumerate(probs):
        name = config.SOC_CLASSES[i] if i < len(config.SOC_CLASSES) else f"Class_{i}"
        results[name] = round(float(prob), 4)

    return results


def print_predictions(predictions: dict[str, float], smiles: str, top_k: int = 10) -> None:
    """Pretty-print the top-K predicted side effects."""
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

    print("\n" + "=" * 70)
    print(f"  SIDE-EFFECT PREDICTIONS")
    print(f"  Drug SMILES: {smiles[:60]}{'…' if len(smiles) > 60 else ''}")
    print("=" * 70)

    for i, (name, prob) in enumerate(sorted_preds[:top_k]):
        bar = "█" * int(prob * 40)
        risk = "⚠️  HIGH" if prob > 0.7 else ("⚡ MED" if prob > 0.4 else "   low")
        print(f"  {i+1:2d}. {name:55s}  {prob:.3f}  {bar}  {risk}")

    print("-" * 70)
    print(f"  Showing top {min(top_k, len(sorted_preds))} of {len(predictions)} classes")
    print("=" * 70)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model, bio_dim = load_model(args.checkpoint, device)

    # Build bio context
    bio_vec = build_bio_context(
        target_genes=args.targets or [],
        bio_dim=bio_dim,
        use_spoke=args.use_spoke,
        vocab_path=config.SIDER_DIR / "bio_vocab.npz" if args.use_spoke else None,
    )

    # Predict
    predictions = predict(model, args.smiles, bio_vec, device)
    print_predictions(predictions, args.smiles, top_k=args.top_k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Predict side effects for a novel drug")
    p.add_argument("--smiles",      type=str, required=True, help="Drug SMILES string")
    p.add_argument("--targets",     type=str, nargs="*", default=None, help="Known protein targets (gene names)")
    p.add_argument("--checkpoint",  type=str, default=str(config.CHECKPOINT_DIR / "best_model.pt"))
    p.add_argument("--use-spoke",   action="store_true", help="Query SPOKE API for bio context")
    p.add_argument("--top-k",       type=int, default=10, help="Show top-K predictions")
    main(p.parse_args())
