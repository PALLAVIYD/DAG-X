"""
Graph Caching Module (Patent Claim 3)
=====================================

Caches the inferred causal DAG to disk and invalidates the cache
upon detection of schema changes in the input dataset, thereby
reusing graph structure across multiple feature selection invocations.

Schema fingerprinting uses a hash of (column names, dtypes, row count)
to detect when re-inference is needed.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Optional

import networkx as nx
import joblib

from cfss.utils import compute_schema_fingerprint

logger = logging.getLogger("cfss")

# Default cache directory
DEFAULT_CACHE_DIR = Path(".cfss_cache")


def _safe_key(fingerprint: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(fingerprint))


class GraphCache:
    """
    Persistent cache for inferred causal graphs keyed by fingerprint.

    Stores each DAG and metadata under a fingerprint-specific filename so
    concurrent or cross-validation runs on distinct folds/configs do not
    collide or leak across fits.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize the graph cache.

        Args:
            cache_dir: Directory to store cached graphs. Defaults to '.cfss_cache/'.
        """
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _graph_path_for(self, fingerprint: str) -> Path:
        return self.cache_dir / f"causal_graph_{_safe_key(fingerprint)}.joblib"

    def _meta_path_for(self, fingerprint: str) -> Path:
        return self.cache_dir / f"cache_meta_{_safe_key(fingerprint)}.json"

    def get(self, schema_fingerprint: str) -> Optional[nx.DiGraph]:
        """
        Retrieve cached graph if fingerprint matches.

        Args:
            schema_fingerprint: Current dataset/config fingerprint.

        Returns:
            Cached DAG if valid, None if cache miss.
        """
        graph_path = self._graph_path_for(schema_fingerprint)
        meta_path = self._meta_path_for(schema_fingerprint)

        if not graph_path.exists() or not meta_path.exists():
            logger.info("Cache miss: no cached graph found.")
            return None

        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)

            if meta.get("schema_fingerprint") != schema_fingerprint:
                logger.info("Cache invalidated: fingerprint mismatch.")
                self.invalidate(schema_fingerprint)
                return None

            dag = joblib.load(graph_path)
            logger.info("Cache hit: reusing cached causal graph.")
            return dag

        except Exception as e:
            logger.warning(f"Cache read error: {e}. Invalidating.")
            self.invalidate(schema_fingerprint)
            return None

    def put(self, dag: nx.DiGraph, schema_fingerprint: str, method: str = "pc"):
        """
        Store a DAG in the cache with its fingerprint.

        Args:
            dag: The inferred causal DAG.
            schema_fingerprint: Fingerprint of the dataset/config used.
            method: Discovery algorithm used (for metadata).
        """
        import datetime

        graph_path = self._graph_path_for(schema_fingerprint)
        meta_path = self._meta_path_for(schema_fingerprint)

        joblib.dump(dag, graph_path)

        meta = {
            "schema_fingerprint": schema_fingerprint,
            "method": method,
            "num_nodes": dag.number_of_nodes(),
            "num_edges": dag.number_of_edges(),
            "cached_at": datetime.datetime.now().isoformat(),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(
            f"Cached causal graph: {dag.number_of_nodes()} nodes, "
            f"{dag.number_of_edges()} edges."
        )

    def invalidate(self, schema_fingerprint: Optional[str] = None):
        """Remove cached files (for one fingerprint, or all if None)."""
        if schema_fingerprint is not None:
            paths = [
                self._graph_path_for(schema_fingerprint),
                self._meta_path_for(schema_fingerprint),
            ]
        else:
            paths = list(self.cache_dir.glob("causal_graph_*.joblib")) + list(
                self.cache_dir.glob("cache_meta_*.json")
            )
        for path in paths:
            if path.exists():
                path.unlink()
        logger.info("Cache invalidated.")

    def is_valid(self, schema_fingerprint: str) -> bool:
        """Check if cache is valid for the given fingerprint."""
        return self.get(schema_fingerprint) is not None
