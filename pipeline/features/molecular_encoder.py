"""
MoLFormer-XL Molecular Encoder.

Wraps the pretrained MoLFormer-XL model from HuggingFace to produce
fixed-size 768-dim molecular embeddings from SMILES strings.

During fine-tuning the encoder weights are updated with a lower learning
rate (2e-5) while the downstream head uses 1e-3.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class MolecularEncoder(nn.Module):
    """Produces a 768-dim CLS embedding from a SMILES string.
    
    Uses IBM's MoLFormer-XL pretrained on 1.1 B molecules with linear
    attention (O(N) complexity), making it efficient for fine-tuning on
    a T4 GPU.
    
    Args:
        model_name: HuggingFace identifier. Defaults to
            ``ibm-research/MoLFormer-XL-both-10pct``.
        freeze: If True, encoder weights are frozen (useful for
            inference or ablation with no fine-tuning).
    """

    EMBEDDING_DIM = 768

    def __init__(
        self,
        model_name: str = "ibm-research/MoLFormer-XL-both-10pct",
        freeze: bool = False,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

    # ──────────────────────────────────────────────────────────────────────

    def forward(self, smiles_batch: list[str]) -> torch.Tensor:
        """Encode a batch of SMILES strings.
        
        Args:
            smiles_batch: List of SMILES strings (length B).
        
        Returns:
            Tensor of shape ``(B, 768)`` — the [CLS] token embedding
            from MoLFormer-XL.
        """
        tokens = self.tokenizer(
            smiles_batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        # Move tokenised inputs to same device as model
        tokens = {k: v.to(self.encoder.device) for k, v in tokens.items()}

        outputs = self.encoder(**tokens)

        # MoLFormer returns last_hidden_state; take the first token ([CLS])
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        return cls_embedding

    # ──────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode(self, smiles_batch: list[str]) -> torch.Tensor:
        """Non-differentiable encoding (e.g. for pre-computing embeddings).
        
        Returns a CPU tensor.
        """
        self.eval()
        return self.forward(smiles_batch).cpu()

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device
