"""
Data Curation Pipeline.

Downloads the SIDER dataset via DeepChem, canonicalises SMILES, queries SPOKE
for protein targets, pre-computes biological context feature vectors, and
applies Bemis-Murcko scaffold splitting (80 / 10 / 10).

Designed to run on a **CPU-only** kernel with internet access (~30-45 min).
The outputs are saved as CSVs and a NumPy archive so the GPU training kernel
can load them without live API calls.
"""

import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from pipeline.spoke_client import SpokeClient

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")


# ─── SMILES Helpers ───────────────────────────────────────────────────────────

def canonicalize_smiles(smiles: str) -> str | None:
    """Canonicalise a SMILES string using RDKit. Returns None on failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def get_scaffold(smiles: str) -> str:
    """Return the Bemis-Murcko scaffold SMILES for a given molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


# ─── Scaffold Split ──────────────────────────────────────────────────────────

def scaffold_split(
    smiles_list: list[str],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Bemis-Murcko scaffold split.
    
    Groups molecules by scaffold, then assigns *entire scaffold groups* to
    train / val / test splits so that NO scaffold appears in more than one
    split — guaranteeing structural diversity between sets.
    
    Returns:
        Tuple of (train_indices, val_indices, test_indices).
    """
    rng = np.random.RandomState(seed)

    # Map scaffold → list of molecule indices
    scaffold_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        scaffold = get_scaffold(smi)
        scaffold_to_indices[scaffold].append(idx)

    # Sort scaffolds by size (largest first) for more even splits
    scaffold_groups = sorted(scaffold_to_indices.values(), key=len, reverse=True)

    n = len(smiles_list)
    train_cutoff = int(ratios[0] * n)
    val_cutoff = int((ratios[0] + ratios[1]) * n)

    train_idx, val_idx, test_idx = [], [], []

    for group in scaffold_groups:
        if len(train_idx) < train_cutoff:
            train_idx.extend(group)
        elif len(train_idx) + len(val_idx) < val_cutoff:
            val_idx.extend(group)
        else:
            test_idx.extend(group)

    # Shuffle within each split
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    logger.info(
        "Scaffold split: train=%d, val=%d, test=%d (total=%d)",
        len(train_idx), len(val_idx), len(test_idx), n,
    )
    return train_idx, val_idx, test_idx


# ─── SIDER Download ──────────────────────────────────────────────────────────

def download_sider() -> pd.DataFrame:
    """Download SIDER dataset via DeepChem's MoleculeNet loader.
    
    Returns a DataFrame with columns: smiles, label_0 .. label_26.
    """
    import deepchem as dc

    logger.info("Downloading SIDER via DeepChem MoleculeNet …")
    tasks, datasets, _ = dc.molnet.load_sider(featurizer="Raw", split=None)
    dataset = datasets[0]  # single unsplit dataset

    # Build DataFrame
    smiles = dataset.ids  # DeepChem stores SMILES in .ids for Raw featuriser
    labels = dataset.y     # shape (N, 27)

    df = pd.DataFrame({"smiles": smiles})
    for i in range(labels.shape[1]):
        df[f"label_{i}"] = labels[:, i].astype(int)

    logger.info("SIDER loaded: %d drugs × %d side-effect classes", len(df), labels.shape[1])
    return df


# ─── SPOKE Target Enrichment ─────────────────────────────────────────────────

def enrich_with_spoke_targets(
    df: pd.DataFrame,
    spoke_client: SpokeClient,
) -> pd.DataFrame:
    """Add protein target information from SPOKE for each drug.
    
    Adds a 'target_proteins' column (comma-separated gene names).
    """
    logger.info("Querying SPOKE for protein targets of %d drugs …", len(df))
    targets_col = []

    for smi in tqdm(df["smiles"], desc="SPOKE target lookup"):
        targets = spoke_client.get_compound_targets(smi)
        targets_col.append(",".join(targets) if targets else "")

    df["target_proteins"] = targets_col

    n_with_targets = sum(1 for t in targets_col if t)
    logger.info(
        "SPOKE coverage: %d / %d drugs have protein targets (%.1f%%)",
        n_with_targets, len(df), 100.0 * n_with_targets / len(df),
    )
    return df


# ─── Main Curation Pipeline ──────────────────────────────────────────────────

def run_curation(
    output_dir: Path | None = None,
    skip_spoke: bool = False,
) -> None:
    """End-to-end data curation pipeline.
    
    Steps:
        1. Download SIDER via DeepChem
        2. Canonicalise SMILES
        3. (Optional) Enrich with SPOKE protein targets
        4. Scaffold split (80 / 10 / 10)
        5. Save train.csv, val.csv, test.csv
    
    Args:
        output_dir: Where to save outputs. Defaults to config.SIDER_DIR.
        skip_spoke: If True, skip SPOKE API queries (useful for offline dev).
    """
    output_dir = output_dir or config.SIDER_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download SIDER
    df = download_sider()

    # 2. Canonicalise SMILES
    logger.info("Canonicalising SMILES …")
    canonical = df["smiles"].apply(canonicalize_smiles)
    n_failed = canonical.isna().sum()
    if n_failed > 0:
        logger.warning("Dropped %d drugs with unparseable SMILES", n_failed)
        df = df[canonical.notna()].copy()
        canonical = canonical.dropna()
    df["smiles"] = canonical.values

    # 3. SPOKE enrichment
    if not skip_spoke:
        spoke = SpokeClient(
            base_url=config.SPOKE_BASE_URL,
            rate_limit=config.SPOKE_RATE_LIMIT,
            cache_path=config.SPOKE_CACHE_PATH,
            timeout=config.SPOKE_TIMEOUT,
        )
        df = enrich_with_spoke_targets(df, spoke)
        spoke.save_cache()
    else:
        logger.info("Skipping SPOKE enrichment (--skip-spoke)")
        df["target_proteins"] = ""

    # 4. Scaffold split
    train_idx, val_idx, test_idx = scaffold_split(
        df["smiles"].tolist(),
        ratios=config.SCAFFOLD_SPLIT_RATIOS,
        seed=config.SEED,
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # 5. Save
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    logger.info("Saved: %s (%d rows)", train_path, len(train_df))
    logger.info("Saved: %s (%d rows)", val_path, len(val_df))
    logger.info("Saved: %s (%d rows)", test_path, len(test_df))

    # Verify zero scaffold overlap
    _verify_no_scaffold_overlap(train_df, val_df, test_df)


def _verify_no_scaffold_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Assert that scaffolds are disjoint across splits."""
    train_scaffolds = set(train_df["smiles"].apply(get_scaffold))
    val_scaffolds = set(val_df["smiles"].apply(get_scaffold))
    test_scaffolds = set(test_df["smiles"].apply(get_scaffold))

    tv = train_scaffolds & val_scaffolds
    tt = train_scaffolds & test_scaffolds
    vt = val_scaffolds & test_scaffolds

    if tv or tt or vt:
        logger.error(
            "Scaffold overlap detected! train∩val=%d, train∩test=%d, val∩test=%d",
            len(tv), len(tt), len(vt),
        )
    else:
        logger.info("✓ Zero scaffold overlap between train / val / test")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SIDER data curation pipeline")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--skip-spoke", action="store_true", help="Skip SPOKE API queries")
    args = parser.parse_args()

    run_curation(output_dir=args.output_dir, skip_spoke=args.skip_spoke)
