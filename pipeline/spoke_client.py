"""
SPOKE REST API Client.

Rate-limited Python wrapper for the SPOKE knowledge graph REST API
(https://spoke.rbvi.ucsf.edu/api/v1/).

Handles compound lookups (SMILES → InChIKey → SPOKE), gene/protein
neighbourhood queries, response caching, and polite rate-limiting.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchi, InchiToInchiKey

logger = logging.getLogger(__name__)


class SpokeClient:
    """Thin, rate-limited wrapper around the SPOKE v1 REST API."""

    # ── SPOKE edge types we care about ────────────────────────────────────
    EDGE_COMPOUND_BINDS_PROTEIN = "CbP"
    EDGE_COMPOUND_CAUSES_SE = "CcSE"
    EDGE_GENE_PATHWAY = "PARTICIPATES_GpPW"
    EDGE_GENE_BIOPROCESS = "PARTICIPATES_GpBP"
    EDGE_PPI = "INTERACTS_PiP"
    EDGE_ANATOMY_EXPRESSES_GENE = "EXPRESSES_AeG"

    def __init__(
        self,
        base_url: str = "https://spoke.rbvi.ucsf.edu/api/v1",
        rate_limit: float = 0.35,
        cache_path: str | Path | None = None,
        timeout: int = 30,
    ):
        self.base_url = base_url.rstrip("/")
        self.rate_limit = rate_limit
        self.timeout = timeout
        self._last_request_time = 0.0
        self._session = requests.Session()

        # ── Cache ─────────────────────────────────────────────────────────
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            logger.info("Loading SPOKE cache from %s", self.cache_path)
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
            logger.info("Loaded %d cached entries", len(self._cache))

    # ── Core HTTP helper ──────────────────────────────────────────────────

    def _rate_limited_get(self, url: str, params: dict | None = None) -> dict | list | None:
        """GET with rate-limiting and error handling."""
        # Check cache first
        cache_key = f"{url}|{json.dumps(params or {}, sort_keys=True)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Rate limit
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)

        try:
            resp = self._session.get(url, params=params, timeout=self.timeout)
            self._last_request_time = time.time()

            if resp.status_code == 404:
                logger.debug("404 for %s", url)
                self._cache[cache_key] = None
                return None

            resp.raise_for_status()
            data = resp.json()
            self._cache[cache_key] = data
            return data

        except requests.exceptions.RequestException as e:
            logger.warning("SPOKE request failed for %s: %s", url, e)
            return None

    # ── SMILES → InChIKey conversion ──────────────────────────────────────

    @staticmethod
    def smiles_to_inchikey(smiles: str) -> str | None:
        """Convert a SMILES string to an InChIKey via RDKit."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            logger.warning("RDKit could not parse SMILES: %s", smiles)
            return None
        inchi = MolToInchi(mol)
        if inchi is None:
            return None
        return InchiToInchiKey(inchi)

    # ── Compound queries ──────────────────────────────────────────────────

    def search_compound(self, query: str) -> dict | None:
        """Search for a compound by name."""
        url = f"{self.base_url}/search/Compound/{query}"
        return self._rate_limited_get(url)

    @staticmethod
    def _extract_nodes(data: list | dict | None) -> list[dict]:
        """Normalize SPOKE API response into a flat list of node dicts.
        
        SPOKE returns a flat list of objects like:
          [{"data": {"neo4j_type": "Gene", "properties": {"name": ...}}}, ...]
        This helper extracts a uniform list of dicts with keys:
          {"node_type": str, "name": str, "identifier": str, ...}
        """
        if data is None:
            return []

        items = data if isinstance(data, list) else data.get("nodes", [])

        nodes = []
        for item in items:
            inner = item.get("data", {}) if isinstance(item, dict) else {}
            props = inner.get("properties", {})
            nodes.append({
                "node_type": inner.get("neo4j_type", ""),
                "name": props.get("name", ""),
                "identifier": props.get("identifier", ""),
            })
        return nodes

    def get_compound_neighbours(self, inchikey: str, edge_types: list[str] | None = None) -> list | dict | None:
        """Get neighbourhood of a compound by InChIKey.
        
        Args:
            inchikey: InChIKey identifier (without 'inchikey:' prefix).
            edge_types: Optional filter for specific edge types.
        """
        identifier = f"inchikey:{inchikey}"
        url = f"{self.base_url}/neighborhood/Compound/identifier/{identifier}"
        params = {}
        if edge_types:
            params["edge_types"] = ",".join(edge_types)
        return self._rate_limited_get(url, params)

    def get_compound_targets(self, smiles: str) -> list[str]:
        """Get protein targets for a compound given its SMILES.
        
        Returns a list of gene/protein names bound by CbP edges.
        """
        inchikey = self.smiles_to_inchikey(smiles)
        if inchikey is None:
            return []

        data = self.get_compound_neighbours(inchikey, edge_types=[self.EDGE_COMPOUND_BINDS_PROTEIN])
        if data is None:
            return []

        targets = []
        for node in self._extract_nodes(data):
            if node["node_type"] in ("Gene", "Protein"):
                name = node["name"] or node["identifier"]
                if name:
                    targets.append(name)
        return targets

    # ── Gene / Protein queries ────────────────────────────────────────────

    def get_gene_neighbourhood(self, gene_name: str, edge_types: list[str] | None = None) -> dict | None:
        """Get neighbourhood of a gene by name."""
        url = f"{self.base_url}/neighborhood/Gene/name/{gene_name}"
        params = {}
        if edge_types:
            params["edge_types"] = ",".join(edge_types)
        return self._rate_limited_get(url, params)

    def get_gene_pathways(self, gene_name: str) -> list[dict]:
        """Get pathways and biological processes for a gene (GpPW, GpBP edges)."""
        data = self.get_gene_neighbourhood(
            gene_name,
            edge_types=[self.EDGE_GENE_PATHWAY, self.EDGE_GENE_BIOPROCESS],
        )
        if data is None:
            return []

        pathways = []
        for node in self._extract_nodes(data):
            if node["node_type"] in ("BiologicalProcess", "Pathway"):
                pathways.append({
                    "identifier": node["identifier"],
                    "name": node["name"],
                    "type": node["node_type"],
                })
        return pathways

    def get_gene_tissues(self, gene_name: str) -> list[dict]:
        """Get tissues that express a gene (AeG edges)."""
        data = self.get_gene_neighbourhood(
            gene_name,
            edge_types=[self.EDGE_ANATOMY_EXPRESSES_GENE],
        )
        if data is None:
            return []

        tissues = []
        for node in self._extract_nodes(data):
            if node["node_type"] == "Anatomy":
                tissues.append({
                    "identifier": node["identifier"],
                    "name": node["name"],
                })
        return tissues

    def get_gene_ppi(self, gene_name: str) -> list[dict]:
        """Get protein-protein interactions for a gene (PiP edges)."""
        data = self.get_gene_neighbourhood(
            gene_name,
            edge_types=[self.EDGE_PPI],
        )
        if data is None:
            return []

        interactions = []
        for node in self._extract_nodes(data):
            if node["node_type"] in ("Gene", "Protein"):
                interactions.append({
                    "identifier": node["identifier"],
                    "name": node["name"],
                })
        return interactions

    # ── Cache persistence ─────────────────────────────────────────────────

    def save_cache(self) -> None:
        """Persist the response cache to disk."""
        if self.cache_path is None:
            logger.warning("No cache path set — skipping save")
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, indent=2)
        logger.info("Saved %d cache entries to %s", len(self._cache), self.cache_path)

    def __del__(self):
        """Save cache on cleanup (best-effort)."""
        try:
            self.save_cache()
        except Exception:
            pass
