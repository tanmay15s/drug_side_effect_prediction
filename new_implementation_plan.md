# Structure-Aware Drug Side-Effect Prediction for Novel Drugs

## Problem Statement

Your current GNN/MLP approach achieves ~50% accuracy on novel drugs because it learns **transductive graph topology** (which node connects to which) instead of **inductive molecular structure** (what the drug looks like chemically). When a novel drug appears that was never a node in the training graph, the model has zero useful signal — it's essentially random guessing.

**Root cause:** The model's input is a graph node ID or a learned embedding tied to graph position, not the drug's chemical structure. No amount of GNN architecture tuning will fix this if the input representation is fundamentally non-transferable.

## Core Solution: Structure-First, KG-Second

The fix is architecturally simple but requires careful execution:

1. **Replace graph-position features with molecular structure features** — use a pretrained chemical foundation model that understands SMILES
2. **Add KG-derived biological context as auxiliary features** — reuse your existing metapath engine to extract pathway/target/tissue features that ARE transferable (because they come from the drug's known protein targets, not its graph position)
3. **Train with scaffold splits** — guarantee train/test drugs share NO structural scaffolds, forcing the model to learn generalizable chemistry→side-effect mappings

```mermaid
graph LR
    A["Drug SMILES"] --> B["MoLFormer-XL<br/>(Pretrained Encoder)"]
    B --> C["768-dim Chemical<br/>Embedding"]
    
    D["Drug Targets<br/>(UniProt IDs)"] --> E["KG Metapath<br/>Engine"]
    E --> F["Biological Context<br/>Features"]
    
    C --> G["Fusion MLP"]
    F --> G
    G --> H["Multi-Label<br/>Side Effect<br/>Prediction"]
    
    style B fill:#4CAF50,color:white
    style E fill:#2196F3,color:white
    style G fill:#FF9800,color:white
```

---

## User Review Required

> [!IMPORTANT]
> **Base Model Choice:** I recommend **MoLFormer-XL** (`ibm-research/MoLFormer-XL-both-10pct`) over ChemBERTa-2 for two reasons: (1) it was pretrained on 1.1B molecules vs ChemBERTa's ~77M, giving much richer chemical representations, and (2) it uses linear attention with O(N) complexity, which is faster for fine-tuning. However, ChemBERTa-2 is also viable if you prefer a smaller model. **Which do you prefer?**

> [!IMPORTANT]
> **Side-Effect Label Granularity:** SIDER offers two levels:
> - **27 System Organ Classes** (coarse: "Cardiac disorders", "Hepatobiliary disorders") — standard MoleculeNet benchmark
> - **~5,868 individual MedDRA terms** (fine: "tachycardia", "hepatotoxicity") — much harder but more clinically useful
> 
> I recommend starting with the **27 SOC classes** to validate the approach, then optionally expanding. **Do you agree?**

> [!WARNING]
> **SPOKE Access:** SPOKE's full graph is NOT available for bulk download due to licensing. We can only query it via REST API. For the initial implementation, I plan to use the **SIDER dataset directly** (via MoleculeNet/DeepChem) for labels, and your **existing RTX-KG2 mechanistic graph** for biological context features. We can supplement with FAERS data later. **Is this acceptable?**

> [!IMPORTANT]
> **GPU Availability:** Fine-tuning MoLFormer-XL requires a GPU with ≥8GB VRAM (a T4 or better). Do you have access to a GPU locally, or should I design the pipeline for Google Colab / cloud execution?

---

## Proposed Changes

### Phase 1: Data Curation Pipeline

#### [NEW] [data_curation.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/data_curation.py)

Downloads and prepares the SIDER dataset with proper scaffold splitting.

**Key operations:**
1. Download SIDER via DeepChem's MoleculeNet loader (1,427 drugs × 27 SOC labels)
2. Canonicalize all SMILES strings using RDKit
3. Apply **Bemis-Murcko scaffold split** (80/10/10 train/val/test) — this is THE critical step that ensures test drugs have structurally different scaffolds from training drugs
4. For each drug, lookup its known protein targets from DrugBank/UniProt (stored alongside SMILES)
5. Save: `train.csv`, `val.csv`, `test.csv` with columns: `smiles, target_proteins, label_0..label_26`

```python
# Scaffold split ensures NO structural leakage
from rdkit.Chem.Scaffolds import MurckoScaffold

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

# Group by scaffold, then assign groups (not molecules) to splits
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

Extracts transferable biological features from the KG using YOUR EXISTING metapath engine.

**Why this works for novel drugs:** Even if a drug is novel, its protein targets are known (from the drug's mechanism of action). We traverse the KG from those targets — the KG features are about the *targets*, not the *drug node*. This is fully inductive.

**Features extracted (per drug):**
1. **Metapath signature vector** (dim=6): One DWPC score per metapath type (T1_target_phenotype, T2_target_pathway_phenotype, etc.), aggregated across all targets
2. **Target pathway membership** (dim=~300): Binary vector of KEGG/Reactome pathways the drug's targets participate in
3. **Target tissue expression** (dim=~50): Binary vector of tissues where the drug's targets are expressed (from the KG's `expressed_in` edges)
4. **Target protein-protein interaction degree** (dim=1): Average PPI degree of targets (hub targets cause more off-target effects)
5. **Target count** (dim=1): Number of known protein targets

**Total biological context dimension:** ~358 features (compressed to 128 via a learned projection layer)

```python
class BiologicalContextExtractor:
    """Reuses existing metapath_engine.py to extract transferable features."""
    
    def __init__(self, graph, metapath_catalog):
        self.graph = graph
        self.catalog = metapath_catalog
    
    def extract(self, target_ids: list[str]) -> np.ndarray:
        # Run metapath engine from targets (NOT from drug node!)
        df = run_metapath_engine(self.graph, targets, ...)
        
        # Aggregate into fixed-size feature vector
        metapath_scores = df.groupby("metapath")["dwpc_score"].sum()
        pathway_vec = self._get_pathway_membership(target_ids)
        tissue_vec = self._get_tissue_expression(target_ids)
        ppi_degree = self._get_avg_ppi_degree(target_ids)
        
        return np.concatenate([metapath_scores, pathway_vec, tissue_vec, [ppi_degree, len(target_ids)]])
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
│  │  (358 → 128)  │──────┼──── Concatenation (896-dim)   │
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
    def __init__(self, n_labels=27, bio_context_dim=358, hidden_dim=512):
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
- The bio context features come from traversing the KG from *protein targets*, not from the drug's graph node — fully transferable
- At inference time for a novel drug: just provide SMILES + list of target proteins → prediction

---

### Phase 4: Training Pipeline

#### [NEW] [train.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/train.py)

**Training strategy:**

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

6. **Batch size:** 16-32 (limited by GPU memory due to MoLFormer)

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
```

#### [NEW] [train_baseline.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/train_baseline.py)

A simpler baseline for comparison:
- Morgan fingerprint (2048-bit ECFP4) → MLP → 27 labels
- Same scaffold split, same loss function
- This tells us how much value MoLFormer + bio context adds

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

### Phase 6: Integration with Existing System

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
```

#### [NEW] [predict.py](file:///c:/Users/paras/.gemini/antigravity/scratch/Drug-side-effect-kg2/pipeline/predict.py)

End-to-end prediction for a novel drug:
```python
# Usage: python predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --targets PTGS1 PTGS2
# Output: Top predicted side effects with confidence scores + mechanistic explanation from metapath engine
```

---

## New Project Structure

```
Drug-side-effect-kg2/
├── 01_build_graph.py          # (existing) Build KG
├── 03_test_engine.py          # (existing) Test metapath engine  
├── config.py                  # (modified) Add ML config
├── core/                      # (existing) Graph/metapath modules
│   ├── graph_builder.py
│   ├── metapath_engine.py
│   └── gene_resolver.py
├── pipeline/                  # ★ NEW: ML pipeline
│   ├── data_curation.py       # Download SIDER, scaffold split
│   ├── features/
│   │   ├── molecular_encoder.py   # MoLFormer wrapper
│   │   └── biological_context.py  # KG feature extractor
│   ├── model/
│   │   └── side_effect_predictor.py  # Fusion model
│   ├── train.py               # Training loop
│   ├── train_baseline.py      # Morgan FP baseline
│   ├── evaluate.py            # Metrics & analysis
│   └── predict.py             # Inference for novel drugs
├── data/
│   ├── mechanistic_graph.pkl  # (existing)
│   ├── sider/                 # ★ NEW: SIDER dataset
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
│   └── checkpoints/           # ★ NEW: Model weights
└── requirements.txt           # (updated)
```

---

## Open Questions

> [!IMPORTANT]
> **1. Do you have protein target data for SIDER drugs?** The SIDER dataset includes SMILES but NOT protein targets. We need to map drugs → targets to generate biological context features. Options:
> - (A) Look up targets from your existing KG2 graph (drugs that exist in the graph have targets from `interacts_with` edges)
> - (B) Use DrugBank or ChEMBL API to fetch targets
> - (C) Start without bio context features (MoLFormer-only) and add them later
>
> **I recommend option (A) first**, falling back to (C) for drugs not in your KG.

> [!IMPORTANT]  
> **2. FAERS integration timeline:** Would you like to include FAERS data in the initial build, or add it as a follow-up after validating the SIDER-only pipeline? FAERS requires significant preprocessing (deduplication, signal detection) and I recommend deferring it.

> [!IMPORTANT]
> **3. Do you want the model to also produce mechanistic explanations?** We could combine the ML prediction confidences with your existing metapath engine's DWPC evidence to produce hybrid reports (e.g., "Model predicts hepatotoxicity with 87% confidence; metapath evidence: CYP3A4 → BiologicalProcess:xenobiotic metabolism → hepatotoxicity"). This adds implementation complexity but is very valuable for interpretability.

---

## Verification Plan

### Automated Tests
1. **Data integrity:** Assert scaffold split has zero scaffold overlap between train/val/test
2. **Feature sanity:** Verify MoLFormer embeddings for identical SMILES produce identical vectors
3. **Baseline sanity:** Morgan FP + MLP should achieve AUROC > 0.60 on random split (confirming labels are learnable)
4. **Training convergence:** Loss should decrease monotonically for first 5 epochs
5. **Novel drug test:** Run prediction on 5 post-2015 drugs not in SIDER, check predictions against FDA labels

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
| **Train/test split** | Random (data leakage) | Scaffold split (no structural overlap) |
| **Biological context** | Implicitly in graph edges | Explicitly extracted from target proteins via metapaths |
| **Expected novel drug AUROC** | ~0.50 (random) | > 0.70 (target) |

**The key insight:** By using a pretrained molecular model, you're tapping into chemical knowledge from 1.1 billion molecules that your training set of ~1,400 drugs could never provide. The model already knows what different functional groups "do" — you just need to teach it which structural patterns correlate with which side effects.
