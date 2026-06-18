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


class GraphCache:
    """
    Persistent cache for inferred causal graphs with schema-change detection.

    The cache stores:
    - The DAG as a NetworkX DiGraph (serialized via joblib)
    - A schema fingerprint (hash of column names + dtypes + row count)
    - Metadata (timestamp, algorithm used, etc.)

    On subsequent calls, the cache is validated against the current schema.
    If the schema has changed, the cache is invalidated and re-inference is triggered.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize the graph cache.

        Args:
            cache_dir: Directory to store cached graphs. Defaults to '.cfss_cache/'.
        """
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _graph_path(self) -> Path:
        return self.cache_dir / "causal_graph.joblib"

    @property
    def _meta_path(self) -> Path:
        return self.cache_dir / "cache_meta.json"

    def get(self, schema_fingerprint: str) -> Optional[nx.DiGraph]:
        """
        Retrieve cached graph if schema fingerprint matches.

        Args:
            schema_fingerprint: Current dataset schema fingerprint.

        Returns:
            Cached DAG if valid, None if cache miss or schema changed.
        """
        if not self._graph_path.exists() or not self._meta_path.exists():
            logger.info("Cache miss: no cached graph found.")
            return None

        try:
            with open(self._meta_path, "r") as f:
                meta = json.load(f)

            if meta.get("schema_fingerprint") != schema_fingerprint:
                logger.info(
                    "Cache invalidated: schema changed "
                    f"(cached={meta.get('schema_fingerprint')}, "
                    f"current={schema_fingerprint})"
                )
                self.invalidate()
                return None

            dag = joblib.load(self._graph_path)
            logger.info("Cache hit: reusing cached causal graph.")
            return dag

        except Exception as e:
            logger.warning(f"Cache read error: {e}. Invalidating.")
            self.invalidate()
            return None

    def put(self, dag: nx.DiGraph, schema_fingerprint: str, method: str = "pc"):
        """
        Store a DAG in the cache with its schema fingerprint.

        Args:
            dag: The inferred causal DAG.
            schema_fingerprint: Schema fingerprint of the dataset used.
            method: Discovery algorithm used (for metadata).
        """
        import datetime

        joblib.dump(dag, self._graph_path)

        meta = {
            "schema_fingerprint": schema_fingerprint,
            "method": method,
            "num_nodes": dag.number_of_nodes(),
            "num_edges": dag.number_of_edges(),
            "cached_at": datetime.datetime.now().isoformat(),
        }
        with open(self._meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(
            f"Cached causal graph: {dag.number_of_nodes()} nodes, "
            f"{dag.number_of_edges()} edges."
        )

    def invalidate(self):
        """Remove all cached files."""
        for path in [self._graph_path, self._meta_path]:
            if path.exists():
                path.unlink()
        logger.info("Cache invalidated.")

    def is_valid(self, schema_fingerprint: str) -> bool:
        """Check if cache is valid for the given schema."""
        return self.get(schema_fingerprint) is not None
