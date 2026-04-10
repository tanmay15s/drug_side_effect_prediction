"""
Biological Context Feature Extractor.

Queries the SPOKE knowledge graph to build transferable biological
feature vectors for each drug based on its protein targets.

Features are fully inductive — they describe the drug's *targets*,
not the drug's graph position, so they work for novel drugs whose
targets are known.

Feature dimensions (per drug):
  - Pathway membership  ~300  (binary: which pathways are hit)
  - Tissue expression   ~50   (binary: which tissues express targets)
  - PPI degree          1     (mean interaction count of targets)
  - Target count        1     (number of known protein targets)
  Total ≈ 352  (exact dim depends on vocabulary built at curation time)
"""

import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.spoke_client import SpokeClient

logger = logging.getLogger(__name__)


class BiologicalContextExtractor:
    """Builds fixed-size biological context vectors from SPOKE queries.
    
    Two-phase usage:
      1. **Build phase** (``build_vocabularies`` + ``extract``):
         Iterate over all training drugs to discover the full pathway /
         tissue vocabulary, then extract feature vectors for every drug.
      2. **Inference phase** (``extract`` with a frozen vocabulary):
         Query SPOKE for a new drug's targets and produce a feature vector
         using the known vocabulary.
    
    Args:
        spoke_client: An initialised ``SpokeClient``.
    """

    def __init__(self, spoke_client: SpokeClient):
        self.client = spoke_client
        self.pathway_vocab: dict[str, int] = {}   # pathway_id → column index
        self.tissue_vocab: dict[str, int] = {}    # tissue_id  → column index

    # ── Vocabulary building ───────────────────────────────────────────────

    def build_vocabularies(self, all_target_lists: list[list[str]]) -> None:
        """Discover all unique pathways and tissues across the dataset.
        
        Should be called ONCE on the **training set** targets before
        extracting features for any split.
        
        Args:
            all_target_lists: One list of gene names per drug.
        """
        logger.info("Building pathway / tissue vocabularies from %d drugs …", len(all_target_lists))
        all_pathways: set[str] = set()
        all_tissues: set[str] = set()

        unique_genes: set[str] = set()
        for targets in all_target_lists:
            unique_genes.update(targets)

        logger.info("Querying SPOKE for %d unique target genes …", len(unique_genes))
        for gene in tqdm(unique_genes, desc="Vocab discovery"):
            pathways = self.client.get_gene_pathways(gene)
            tissues = self.client.get_gene_tissues(gene)
            all_pathways.update(p["identifier"] for p in pathways)
            all_tissues.update(t["identifier"] for t in tissues)

        # Sort for deterministic ordering
        self.pathway_vocab = {pid: i for i, pid in enumerate(sorted(all_pathways))}
        self.tissue_vocab = {tid: i for i, tid in enumerate(sorted(all_tissues))}

        logger.info(
            "Vocabulary built: %d pathways, %d tissues",
            len(self.pathway_vocab), len(self.tissue_vocab),
        )

    @property
    def feature_dim(self) -> int:
        """Total dimension of the output feature vector."""
        return len(self.pathway_vocab) + len(self.tissue_vocab) + 2  # +2 for ppi_degree, target_count

    # ── Feature extraction ────────────────────────────────────────────────

    def extract(self, target_genes: list[str]) -> np.ndarray:
        """Build a biological context feature vector for one drug.
        
        Args:
            target_genes: List of gene/protein names that the drug binds.
        
        Returns:
            1-D numpy array of shape ``(feature_dim,)``.
        """
        pathway_vec = np.zeros(len(self.pathway_vocab), dtype=np.float32)
        tissue_vec = np.zeros(len(self.tissue_vocab), dtype=np.float32)
        ppi_degrees: list[int] = []

        for gene in target_genes:
            # Pathways & biological processes
            pathways = self.client.get_gene_pathways(gene)
            for p in pathways:
                pid = p["identifier"]
                if pid in self.pathway_vocab:
                    pathway_vec[self.pathway_vocab[pid]] = 1.0

            # Tissue expression
            tissues = self.client.get_gene_tissues(gene)
            for t in tissues:
                tid = t["identifier"]
                if tid in self.tissue_vocab:
                    tissue_vec[self.tissue_vocab[tid]] = 1.0

            # PPI degree
            ppi = self.client.get_gene_ppi(gene)
            ppi_degrees.append(len(ppi))

        avg_ppi = float(np.mean(ppi_degrees)) if ppi_degrees else 0.0
        target_count = float(len(target_genes))

        return np.concatenate([pathway_vec, tissue_vec, [avg_ppi, target_count]])

    # ── Batch extraction ──────────────────────────────────────────────────

    def extract_batch(self, target_lists: list[list[str]]) -> np.ndarray:
        """Extract bio context features for a batch of drugs.
        
        Args:
            target_lists: One list of gene names per drug.
        
        Returns:
            2-D numpy array of shape ``(N, feature_dim)``.
        """
        features = []
        for targets in tqdm(target_lists, desc="Bio context extraction"):
            features.append(self.extract(targets))
        return np.stack(features)

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """Save vocabularies and metadata."""
        np.savez(
            path,
            pathway_keys=np.array(list(self.pathway_vocab.keys())),
            tissue_keys=np.array(list(self.tissue_vocab.keys())),
        )
        logger.info("Saved bio context vocabularies to %s", path)

    def load(self, path: Path) -> None:
        """Load vocabularies from a previously saved file."""
        data = np.load(path, allow_pickle=True)
        self.pathway_vocab = {k: i for i, k in enumerate(data["pathway_keys"])}
        self.tissue_vocab = {k: i for i, k in enumerate(data["tissue_keys"])}
        logger.info(
            "Loaded vocabularies: %d pathways, %d tissues",
            len(self.pathway_vocab), len(self.tissue_vocab),
        )
