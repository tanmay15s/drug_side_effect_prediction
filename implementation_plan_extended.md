# Structure-Aware Drug Side-Effect Prediction for Novel Drugs

## Problem Statement

Your current GNN/MLP approach achieves ~50% accuracy on novel drugs because it learns **transductive graph topology** (which node connects to which) instead of **inductive molecular structure** (what the drug looks like chemically). When a novel drug appears that was never a node in the training graph, the model has zero useful signal — it's essentially random guessing.

**Root cause:** The model's input is a graph node ID or a learned embedding tied to graph position, not the drug's chemical structure. No amount of GNN architecture tuning will fix this if the input representation is fundamentally non-transferable.

## Confirmed Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Base Model** | MoLFormer-XL (`ibm-research/MoLFormer-XL-both-10pct`) | Pretrained on 1.1B molecules, linear attention O(N) |
| **Label Granularity** | 27 System Organ Classes (MedDRA SOC) | Standard benchmark, validate approach first |
| **Biological Context Source** | **SPOKE REST API** (replaces RTX-KG2) | Better curated, richer drug-target-pathway data |
| **GPU** | Kaggle T4 (16 GB VRAM) | Sufficient for MoLFormer-XL fine-tuning |
| **Novel Drug Input** | SMILES string + protein targets | Fully inductive — no graph node needed |

## Core Solution: Structure-First, KG-Second

```mermaid
graph LR
    A["Drug SMILES"] --> B["MoLFormer-XL<br/>(Pretrained Encoder)"]
    B --> C["768-dim Chemical<br/>Embedding"]
    
    D["Drug Targets<br/>(Gene Names)"] --> E["SPOKE API<br/>Bio Context"]
    E --> F["Biological Context<br/>Features"]
    
    C --> G["Fusion MLP"]
    F --> G
    G --> H["Multi-Label<br/>Side Effect<br/>Prediction<br/>(27 SOC classes)"]
    
    style B fill:#4CAF50,color:white
    style E fill:#2196F3,color:white
    style G fill:#FF9800,color:white
```

---

## Proposed Changes

### Phase 1: Data Curation Pipeline

#### [NEW] [spoke_client.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/spoke_client.py)

Rate-limited Python wrapper for the SPOKE REST API (`https://spoke.rbvi.ucsf.edu/api/v1/`).

**SPOKE API Details (verified working):**

| Endpoint | Purpose | Example |
|----------|---------|---------|
| `/search/Compound/{query}` | Find compound by name | Returns InChIKey identifiers |
| `/neighborhood/Compound/identifier/{id}` | Get compound neighbors | Proteins, SideEffects, etc. |
| `/neighborhood/Gene/name/{gene}` | Get gene neighbors | Pathways, Anatomy, PPI |

**Key SPOKE edge types we'll use:**

| Edge Type | Meaning | Source DB |
|-----------|---------|-----------|
| `CbP` | Compound-BINDS-Protein | BindingDB, DrugCentral, ChEMBL |
| `CcSE` | Compound-CAUSES-SideEffect | **SIDER** |
| `PARTICIPATES_GpBP` | Gene → BiologicalProcess | GO |
| `PARTICIPATES_GpPW` | Gene → Pathway | Reactome, KEGG |
| `INTERACTS_PiP` | Protein-Protein Interaction | STRING |
| `EXPRESSES_AeG` | Anatomy-Expresses-Gene | Protein Atlas |

**SPOKE identifiers:** Compounds use `inchikey:` format (e.g., `inchikey:BSYNRYMUTXBXSQ-UHFFFAOYSA-N` for Aspirin). We convert SMILES → InChIKey via RDKit for lookups.

**Rate limiting:** 0.35s delay between requests (be kind to the API). For ~1,400 SIDER drugs with multiple queries each, expect ~30-45 min for full extraction. Results are cached to `data/sider/spoke_cache.json`.

#### [NEW] [data_curation.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/data_curation.py)

Downloads and prepares the SIDER dataset with SPOKE enrichment and scaffold splitting.

**Key operations:**
1. Download SIDER via DeepChem's MoleculeNet loader (1,427 drugs × 27 SOC labels)
2. Canonicalize all SMILES strings using RDKit
3. For each drug, convert SMILES → InChIKey → query SPOKE for protein targets (`CbP` edges)
4. Apply **Bemis-Murcko scaffold split** (80/10/10 train/val/test) — ensures test drugs have structurally different scaffolds from training drugs
5. Save: `train.csv`, `val.csv`, `test.csv` with columns: `smiles, target_proteins, label_0..label_26`

```python
# Scaffold split ensures NO structural leakage
from rdkit.Chem.Scaffolds import MurckoScaffold

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

# Group by scaffold, then assign GROUPS (not molecules) to splits
# → Test drugs will have DIFFERENT core rings from train drugs
```

---

### Phase 2: Feature Engineering

#### [NEW] [features/molecular_encoder.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/features/molecular_encoder.py)

Wraps MoLFormer-XL to produce fixed-size molecular embeddings from SMILES.

**Architecture:**
- Load pretrained `ibm-research/MoLFormer-XL-both-10pct` from HuggingFace
- Tokenize SMILES → pass through MoLFormer encoder → extract `[CLS]` token embedding (768-dim)
- During fine-tuning: encoder weights are updated (not frozen) with a lower learning rate (2e-5 for encoder vs 1e-3 for head)

```python
from transformers import AutoModel, AutoTokenizer

class MolecularEncoder(nn.Module):
    def __init__(self, model_name="ibm-research/MoLFormer-XL-both-10pct"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    def forward(self, smiles_batch):
        tokens = self.tokenizer(smiles_batch, padding=True, return_tensors="pt")
        outputs = self.encoder(**tokens)
        return outputs.last_hidden_state[:, 0, :]  # [CLS] token → (B, 768)
```

#### [NEW] [features/biological_context.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/features/biological_context.py)

Extracts transferable biological features from **SPOKE** for each drug's protein targets.

**Why this works for novel drugs:** Even if a drug is novel, its protein targets are known (from the drug's mechanism of action). We query SPOKE for those targets' biological context — the features are about the *targets*, not the *drug*. This is fully inductive.

**Features extracted (per drug) via SPOKE API:**

| Feature | Dim | SPOKE Query | Description |
|---------|-----|-------------|-------------|
| Pathway membership | ~300 | `GpPW`, `GpBP` edges from each target gene | Binary vector: which pathways are hit |
| Tissue expression | ~50 | `AeG` edges from each target gene | Binary vector: which tissues express targets |
| PPI degree | 1 | `PiP` edges from each target protein | Avg interaction count (hub = more off-target) |
| Target count | 1 | Direct count | Number of known protein targets |

**Total biological context dimension:** ~352 features (compressed to 128 via a learned projection layer in the model)

**Pre-computation:** All SPOKE queries are done during data curation (Phase 1) and cached. At training time, bio context is loaded from pre-computed vectors — no live API calls during training.

```python
class BiologicalContextExtractor:
    """Queries SPOKE API to build bio context feature vectors."""
    
    def __init__(self, spoke_client: SpokeClient):
        self.client = spoke_client
        self.pathway_vocab = {}   # Built during first pass
        self.tissue_vocab = {}
    
    def extract(self, target_genes: list[str]) -> np.ndarray:
        # For each target gene, query SPOKE for pathways, tissues, PPI
        all_pathways = set()
        all_tissues = set()
        ppi_degrees = []
        
        for gene in target_genes:
            pathways = self.client.get_gene_pathways(gene)
            tissues = self.client.get_gene_tissues(gene)
            ppi = self.client.get_gene_ppi(gene)
            
            all_pathways.update(p["identifier"] for p in pathways)
            all_tissues.update(t["identifier"] for t in tissues)
            ppi_degrees.append(len(ppi))
        
        # Convert to fixed-size vectors
        pathway_vec = self._to_binary_vec(all_pathways, self.pathway_vocab)
        tissue_vec = self._to_binary_vec(all_tissues, self.tissue_vocab)
        avg_ppi = np.mean(ppi_degrees) if ppi_degrees else 0
        
        return np.concatenate([pathway_vec, tissue_vec, [avg_ppi, len(target_genes)]])
```

---

### Phase 3: Model Architecture

#### [NEW] [model/side_effect_predictor.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/model/side_effect_predictor.py)

**Multi-Modal Fusion Architecture:**

```
┌─────────────────────────────────────────────────────────┐
│                    SMILES Input                         │
│                        │                                │
│                  ┌─────▼──────┐                         │
│                  │ MoLFormer  │  (pretrained, fine-tuned)│
│                  │  Encoder   │                         │
│                  └─────┬──────┘                         │
│                        │ 768-dim                        │
│                  ┌─────▼──────┐                         │
│                  │  LayerNorm │                         │
│                  │  + Dropout │                         │
│                  └─────┬──────┘                         │
│                        │                                │
│  ┌──────────────┐      │                                │
│  │  Bio Context  │      │                                │
│  │  (352 → 128)  │──────┼──── Concatenation (896-dim)   │
│  └──────────────┘      │                                │
│                  ┌─────▼──────┐                         │
│                  │ Fusion MLP │                         │
│                  │ 896→512→256│                         │
│                  │  +BN +ReLU │                         │
│                  │  +Dropout  │                         │
│                  └─────┬──────┘                         │
│                        │                                │
│                  ┌─────▼──────┐                         │
│                  │ Output Head│                         │
│                  │  256 → 27  │                         │
│                  └─────┬──────┘                         │
│                        │                                │
│                    27 logits → BCEWithLogitsLoss         │
└─────────────────────────────────────────────────────────┘
```

```python
class SideEffectPredictor(nn.Module):
    def __init__(self, n_labels=27, bio_context_dim=352, hidden_dim=512):
        super().__init__()
        
        # Chemical encoder (pretrained, fine-tuned with lower LR)
        self.mol_encoder = MolecularEncoder()  # outputs 768-dim
        
        # Biological context projection
        self.bio_proj = nn.Sequential(
            nn.Linear(bio_context_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # Fusion MLP
        fused_dim = 768 + 128  # = 896
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Multi-label output
        self.head = nn.Linear(hidden_dim // 2, n_labels)
    
    def forward(self, smiles, bio_context):
        mol_emb = self.mol_encoder(smiles)       # (B, 768)
        bio_emb = self.bio_proj(bio_context)      # (B, 128)
        fused = torch.cat([mol_emb, bio_emb], dim=1)  # (B, 896)
        features = self.fusion(fused)             # (B, 256)
        logits = self.head(features)              # (B, 27)
        return logits
```

**Why this architecture fixes the 50% problem:**
- The MoLFormer encoder produces a rich 768-dim embedding from the SMILES *string alone* — no graph position needed
- It was pretrained on 1.1B molecules, so it already "understands" functional groups, ring systems, pharmacophores
- The bio context features come from querying SPOKE about *protein targets*, not the *drug node* — fully transferable to novel drugs
- At inference time for a novel drug: just provide SMILES + list of target proteins → prediction

---

### Phase 4: Training Pipeline

#### [NEW] [train.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/train.py)

**Training strategy (optimized for Kaggle T4, 16GB VRAM):**

1. **Loss function:** `BCEWithLogitsLoss` with `pos_weight` to handle class imbalance
   - Calculate `pos_weight[i] = num_negative[i] / num_positive[i]` per side-effect class
   - This prevents the model from predicting all-zeros for rare side effects

2. **Optimizer:** AdamW with differential learning rates:
   - MoLFormer encoder: `lr=2e-5` (fine-tune gently — don't destroy pretrained knowledge)
   - Fusion MLP + Bio projection: `lr=1e-3` (train aggressively — these are randomly initialized)

3. **Scheduler:** Linear warmup (500 steps) + cosine decay

4. **Regularization:**
   - Dropout: 0.3 in fusion, 0.1 in bio projection
   - Weight decay: 0.01
   - Early stopping: patience=10 epochs on validation AUROC

5. **Epochs:** 50 max (expect convergence ~20-30 with early stopping)

6. **Batch size:** 16 (Kaggle T4 safe; can try 32 with gradient accumulation)

7. **Mixed precision:** `torch.cuda.amp` for faster training on T4

```python
# Critical: different learning rates for pretrained vs new layers
optimizer = AdamW([
    {"params": model.mol_encoder.parameters(), "lr": 2e-5},
    {"params": model.bio_proj.parameters(),    "lr": 1e-3},
    {"params": model.fusion.parameters(),      "lr": 1e-3},
    {"params": model.head.parameters(),        "lr": 1e-3},
], weight_decay=0.01)

# Critical: class-weighted loss for imbalanced side effects
pos_weight = calculate_pos_weight(train_labels)  # shape (27,)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# Mixed precision for T4 speed
scaler = torch.cuda.amp.GradScaler()
```

> [!NOTE]
> **Kaggle T4 Considerations:**
> - T4 has 16GB VRAM — MoLFormer-XL (~350M params) + fusion head will use ~6-8GB, leaving room for batch activations
> - Use `float16` mixed precision to halve memory usage of activations
> - Kaggle sessions max 12h GPU — training should complete in ~2-4h for 50 epochs on 1,400 drugs
> - Data curation (SPOKE API queries) should be run on CPU-only kernel first, then upload the cached data to the GPU kernel

#### [NEW] [train_baseline.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/train_baseline.py)

A simpler baseline for comparison:
- Morgan fingerprint (2048-bit ECFP4) → MLP → 27 labels
- Same scaffold split, same loss function
- This tells us how much value MoLFormer + bio context adds over raw fingerprints

---

### Phase 5: Evaluation

#### [NEW] [evaluate.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/evaluate.py)

**Metrics (all computed on the scaffold-split test set):**

| Metric | What it measures | Target |
|--------|-----------------|--------|
| **AUROC (macro)** | Overall discrimination ability | > 0.75 |
| **AUROC (per-class)** | Per-side-effect performance | Identify weak classes |
| **AUPRC (macro)** | Precision at various recall thresholds | > 0.50 |
| **F1 (threshold=0.5)** | Hard prediction quality | > 0.55 |
| **Novel Drug AUROC** | Performance ONLY on test drugs with unique scaffolds | > 0.70 |

**Additional analysis:**
- **Ablation study:** MoLFormer-only vs Bio-context-only vs Fused model
- **Attention visualization:** Which SMILES tokens does MoLFormer attend to for each side effect?
- **Comparison with your current metapath engine:** How do ML predictions correlate with DWPC scores?

---

### Phase 6: Integration & Config

#### [MODIFY] [config.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/config.py)

Add new configuration for the ML pipeline:
```python
# ML Pipeline Config
MOLFORMER_MODEL = "ibm-research/MoLFormer-XL-both-10pct"
N_SIDE_EFFECT_CLASSES = 27
SCAFFOLD_SPLIT_RATIOS = (0.8, 0.1, 0.1)
TRAIN_BATCH_SIZE = 16
MOLFORMER_LR = 2e-5
FUSION_LR = 1e-3
MAX_EPOCHS = 50
EARLY_STOP_PATIENCE = 10

# SPOKE API Config
SPOKE_BASE_URL = "https://spoke.rbvi.ucsf.edu/api/v1"
SPOKE_RATE_LIMIT = 0.35  # seconds between requests
```

#### [NEW] [predict.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/predict.py)

End-to-end prediction for a novel drug:
```python
# Usage: python predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --targets PTGS1 PTGS2
# Output: Top predicted side effects with confidence scores
```

---

## New Project Structure

```
Drug-side-effect-kg2/
├── 01_build_graph.py          # (existing) Build KG
├── 03_test_engine.py          # (existing) Test metapath engine  
├── config.py                  # (modified) Add ML + SPOKE config
├── core/                      # (existing) Graph/metapath modules
│   ├── graph_builder.py
│   ├── metapath_engine.py
│   └── gene_resolver.py
├── pipeline/                  # ★ NEW: ML pipeline
│   ├── spoke_client.py        # SPOKE REST API wrapper
│   ├── data_curation.py       # Download SIDER, SPOKE targets, scaffold split
│   ├── features/
│   │   ├── molecular_encoder.py   # MoLFormer-XL wrapper
│   │   └── biological_context.py  # SPOKE bio feature extractor
│   ├── model/
│   │   └── side_effect_predictor.py  # Fusion model
│   ├── train.py               # Training loop (Kaggle T4 optimized)
│   ├── train_baseline.py      # Morgan FP baseline
│   ├── evaluate.py            # Metrics & analysis
│   └── predict.py             # Inference for novel drugs
├── data/
│   ├── mechanistic_graph.pkl  # (existing)
│   ├── sider/                 # ★ NEW: SIDER dataset
│   │   ├── spoke_cache.json   # Cached SPOKE API responses
│   │   ├── bio_context.npz    # Pre-computed bio feature vectors
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── checkpoints/           # ★ NEW: Model weights
└── requirements.txt           # (updated)
```

---

## Execution Strategy for Kaggle

> [!IMPORTANT]
> **Two-kernel approach** (because SPOKE API needs internet, GPU kernel has limited hours):
> 
> **Kernel 1 — CPU, Internet On (~45 min):**
> 1. Download SIDER via DeepChem
> 2. Run SPOKE API queries for all 1,427 drugs (targets, pathways, tissues, PPI)
> 3. Cache results → `spoke_cache.json`
> 4. Pre-compute biological context feature vectors → `bio_context.npz`
> 5. Apply scaffold split → `train.csv`, `val.csv`, `test.csv`
> 6. Save as Kaggle dataset for Kernel 2
> 
> **Kernel 2 — T4 GPU, Internet On (~2-4 hours):**
> 1. Load pre-processed data from Kernel 1
> 2. Download MoLFormer-XL weights from HuggingFace
> 3. Train fusion model with mixed precision
> 4. Evaluate on scaffold-split test set
> 5. Save model checkpoint

---

## Verification Plan

### Automated Tests
1. **Data integrity:** Assert scaffold split has zero scaffold overlap between train/val/test
2. **SPOKE coverage:** Log how many SIDER drugs have SPOKE targets (expect ~70-80%)
3. **Feature sanity:** Verify MoLFormer embeddings for identical SMILES produce identical vectors
4. **Baseline sanity:** Morgan FP + MLP should achieve AUROC > 0.60 on random split (confirming labels are learnable)
5. **Training convergence:** Loss should decrease monotonically for first 5 epochs
6. **Novel drug test:** Run prediction on 5 post-2015 drugs not in SIDER, check predictions against FDA labels

### Manual Verification
- Compare model's top-5 predicted side effects for aspirin, metformin, and erlotinib against known FDA labels
- Verify that model performance on scaffold-split test set is significantly better than 50% (the current baseline)
- Check that adding biological context features improves over MoLFormer-only

---

## Why This Will Work (And Why Your Current Approach Doesn't)

| Aspect | Your Current GNN/MLP | This Approach |
|--------|---------------------|---------------|
| **Drug representation** | Graph node ID / learned embedding | SMILES → MoLFormer (pretrained on 1.1B molecules) |
| **What it learns** | "Drug X is connected to side effect Y" | "Drugs with this functional group cause this side effect" |
| **Novel drug handling** | ❌ No embedding exists → random guess | ✅ Just tokenize the SMILES string |
| **Biological context** | Implicitly in graph edges | Explicitly from SPOKE: target pathways, tissues, PPI |
| **Train/test split** | Random (data leakage) | Scaffold split (no structural overlap) |
| **Expected novel drug AUROC** | ~0.50 (random) | > 0.70 (target) |

**The key insight:** By using a pretrained molecular model, you're tapping into chemical knowledge from 1.1 billion molecules that your training set of ~1,400 drugs could never provide. The model already knows what different functional groups "do" — you just need to teach it which structural patterns correlate with which side effects.
