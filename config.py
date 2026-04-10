"""
Configuration for Drug Side-Effect Prediction Pipeline.

Central config for ML pipeline, SPOKE API, model hyperparameters, and paths.
"""
import os
from pathlib import Path

# ─── Project Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = PROJECT_ROOT / "data"
SIDER_DIR = DATA_DIR / "sider"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"

# ─── SPOKE API Config ─────────────────────────────────────────────────────────
SPOKE_BASE_URL = "https://spoke.rbvi.ucsf.edu/api/v1"
SPOKE_RATE_LIMIT = 0.35          # seconds between requests (be kind to the API)
SPOKE_CACHE_PATH = SIDER_DIR / "spoke_cache.json"
SPOKE_TIMEOUT = 30               # request timeout in seconds

# ─── MoLFormer Config ─────────────────────────────────────────────────────────
MOLFORMER_MODEL = "ibm-research/MoLFormer-XL-both-10pct"
MOLFORMER_EMBEDDING_DIM = 768

# ─── Side-Effect Labels ───────────────────────────────────────────────────────
N_SIDE_EFFECT_CLASSES = 27
SOC_CLASSES = [
    "Hepatobiliary disorders",
    "Metabolism and nutrition disorders",
    "Product issues",
    "Eye disorders",
    "Investigations",
    "Musculoskeletal and connective tissue disorders",
    "Gastrointestinal disorders",
    "Social circumstances",
    "Immune system disorders",
    "Reproductive system and breast disorders",
    "Neoplasms benign, malignant and unspecified",
    "General disorders and administration site conditions",
    "Endocrine disorders",
    "Surgical and medical procedures",
    "Vascular disorders",
    "Blood and lymphatic system disorders",
    "Skin and subcutaneous tissue disorders",
    "Congenital, familial and genetic disorders",
    "Infections and infestations",
    "Respiratory, thoracic and mediastinal disorders",
    "Psychiatric disorders",
    "Renal and urinary disorders",
    "Pregnancy, puerperium and perinatal conditions",
    "Ear and labyrinth disorders",
    "Cardiac disorders",
    "Nervous system disorders",
    "Injury, poisoning and procedural complications",
]

# ─── Data Split ────────────────────────────────────────────────────────────────
SCAFFOLD_SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train / val / test

# ─── Biological Context ───────────────────────────────────────────────────────
BIO_CONTEXT_PATH = SIDER_DIR / "bio_context.npz"
BIO_CONTEXT_DIM = 352             # pathway (~300) + tissue (~50) + ppi_degree + target_count

# ─── Training Hyperparameters ─────────────────────────────────────────────────
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
MOLFORMER_LR = 2e-5               # fine-tune encoder gently
FUSION_LR = 1e-3                  # train new layers aggressively
WEIGHT_DECAY = 0.01
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 10
WARMUP_STEPS = 500

# ─── Mixed Precision ──────────────────────────────────────────────────────────
USE_AMP = True                    # automatic mixed precision for T4/A100

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
