"""
Side-Effect Predictor — Multi-Modal Fusion Model.

Architecture:
  SMILES → MoLFormer-XL (768-d) ─┐
                                  ├─ Fusion MLP (896→512→256) → 27 logits
  Bio Context (352 → 128-d)  ────┘

Loss: BCEWithLogitsLoss with per-class pos_weight for class imbalance.
"""

import torch
import torch.nn as nn

from pipeline.features.molecular_encoder import MolecularEncoder


class SideEffectPredictor(nn.Module):
    """Multi-modal fusion model for drug side-effect prediction.
    
    Fuses MoLFormer-XL chemical embeddings (768-dim) with SPOKE-derived
    biological context features to predict 27 MedDRA System Organ Classes.
    
    Args:
        n_labels: Number of side-effect classes (27 SOC).
        bio_context_dim: Dimension of pre-computed bio context vectors.
        hidden_dim: Width of the fusion MLP.
        molformer_name: HuggingFace model identifier.
        freeze_encoder: Freeze MoLFormer weights (for ablation).
    """

    def __init__(
        self,
        n_labels: int = 27,
        bio_context_dim: int = 352,
        hidden_dim: int = 512,
        molformer_name: str = "ibm-research/MoLFormer-XL-both-10pct",
        freeze_encoder: bool = False,
    ):
        super().__init__()

        # ── Chemical encoder (pretrained, fine-tuned with lower LR) ──────
        self.mol_encoder = MolecularEncoder(
            model_name=molformer_name,
            freeze=freeze_encoder,
        )

        # ── Biological context projection (352 → 128) ───────────────────
        self.bio_proj = nn.Sequential(
            nn.Linear(bio_context_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        # ── Fusion MLP ───────────────────────────────────────────────────
        fused_dim = MolecularEncoder.EMBEDDING_DIM + 128  # 768 + 128 = 896
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),        # 896 → 512
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),  # 512 → 256
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # ── Multi-label output head ──────────────────────────────────────
        self.head = nn.Linear(hidden_dim // 2, n_labels)  # 256 → 27

    # ──────────────────────────────────────────────────────────────────────

    def forward(
        self,
        smiles: list[str],
        bio_context: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.
        
        Args:
            smiles: List of SMILES strings (length B).
            bio_context: Tensor of shape ``(B, bio_context_dim)``.
        
        Returns:
            Raw logits of shape ``(B, n_labels)`` — apply sigmoid for
            probabilities, or use ``BCEWithLogitsLoss`` directly.
        """
        mol_emb = self.mol_encoder(smiles)             # (B, 768)
        bio_emb = self.bio_proj(bio_context)            # (B, 128)
        fused = torch.cat([mol_emb, bio_emb], dim=1)   # (B, 896)
        features = self.fusion(fused)                   # (B, 256)
        logits = self.head(features)                    # (B, 27)
        return logits

    # ── Helpers ───────────────────────────────────────────────────────────

    def get_parameter_groups(self, encoder_lr: float, head_lr: float) -> list[dict]:
        """Return parameter groups with differential learning rates.
        
        This is the key to fine-tuning: the pretrained MoLFormer encoder
        is updated gently (2e-5) while the randomly-initialised fusion
        head is trained aggressively (1e-3).
        """
        return [
            {"params": self.mol_encoder.parameters(), "lr": encoder_lr},
            {"params": self.bio_proj.parameters(),    "lr": head_lr},
            {"params": self.fusion.parameters(),      "lr": head_lr},
            {"params": self.head.parameters(),        "lr": head_lr},
        ]
