"""
Shared data structures and utility functions for the CFSS pipeline.

Defines the core dataclasses used across all pipeline stages:
- IdentifiabilityResult: output of Step 2 (identifiability checking)
- CausalEffectEstimate: output of Step 3 (do-calculus engine)
- RankingResult: output of Step 4 (ranking & filtering)
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
import logging

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logger = logging.getLogger("cfss")
handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("[CFSS %(levelname)s] %(message)s")
)
if not logger.handlers:
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Enum-like constants for identification strategies
# ---------------------------------------------------------------------------
STRATEGY_BACKDOOR = "backdoor"
STRATEGY_FRONTDOOR = "frontdoor"
STRATEGY_IPW = "ipw"
STRATEGY_NONE = "none"


# ---------------------------------------------------------------------------
# Core Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class IdentifiabilityResult:
    """
    Result of identifiability analysis for a single feature.

    Attributes:
        feature: Name of the feature variable.
        identifiable: Whether P(Y|do(X)) is identifiable from the DAG.
        strategy: Which adjustment strategy applies ('backdoor', 'frontdoor', 'none').
        adjustment_set: Set of variables to adjust for (backdoor set or mediators).
        explanation: Human-readable explanation of the identifiability result.
    """
    feature: str
    identifiable: bool
    strategy: str = STRATEGY_NONE
    adjustment_set: set = field(default_factory=set)
    explanation: str = ""


@dataclass
class CausalEffectEstimate:
    """
    Result of causal effect estimation for a single feature.

    Attributes:
        feature: Name of the feature variable.
        effect_size: Estimated ATE (continuous Y) or ACE (binary Y).
        ci_lower: Lower bound of bootstrap confidence interval.
        ci_upper: Upper bound of bootstrap confidence interval.
        strategy_used: Which estimation strategy was applied.
        p_value: Statistical significance (two-sided).
        significant: Whether the CI excludes zero.
    """
    feature: str
    effect_size: float
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    strategy_used: str = STRATEGY_BACKDOOR
    p_value: float = 1.0
    significant: bool = False
    standardized_effect: Optional[float] = None

    @property
    def abs_effect(self) -> float:
        """Absolute value of the causal effect size."""
        return abs(self.effect_size)

    @property
    def rank_score(self) -> float:
        """Scale-invariant magnitude used for feature ranking when available."""
        if self.standardized_effect is not None:
            return abs(self.standardized_effect)
        return self.abs_effect


@dataclass
class RankingResult:
    """
    Complete output of the causal effect ranking and filtering stage.

    Attributes:
        selected_features: Ordered list of feature names that passed causal filtering.
        rankings: All causal effect estimates, sorted by |effect_size| descending.
        rejected_features: Features rejected because their CI includes zero.
        non_identifiable_features: Features flagged for human review.
    """
    selected_features: list = field(default_factory=list)
    rankings: list = field(default_factory=list)
    rejected_features: list = field(default_factory=list)
    non_identifiable_features: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def detect_variable_type(series: pd.Series) -> str:
    """
    Detect whether a pandas Series is 'discrete' or 'continuous'.

    Uses heuristics:
    - If dtype is categorical/object/bool → discrete
    - If number of unique values ≤ 10 → discrete
    - Otherwise → continuous
    """
    if series.dtype.name in ("category", "object", "bool"):
        return "discrete"
    if series.nunique() <= 10:
        return "discrete"
    return "continuous"


def detect_data_types(df: pd.DataFrame) -> str:
    """
    Classify entire DataFrame as 'discrete', 'continuous', or 'mixed'.

    Returns:
        'discrete' if all columns are discrete,
        'continuous' if all are continuous,
        'mixed' otherwise.
    """
    types = set(detect_variable_type(df[col]) for col in df.columns)
    if types == {"discrete"}:
        return "discrete"
    elif types == {"continuous"}:
        return "continuous"
    else:
        return "mixed"


def binarize_treatment(series: pd.Series) -> pd.Series:
    """
    Convert a continuous or multi-valued treatment to binary (0/1)
    using median split for causal effect estimation.
    """
    if series.nunique() == 2:
        vals = sorted(series.unique())
        return (series == vals[1]).astype(int)
    median_val = series.median()
    return (series > median_val).astype(int)


def compute_schema_fingerprint(df: pd.DataFrame) -> str:
    """
    Compute a fingerprint of the DataFrame schema for cache invalidation.
    Includes column names, dtypes, and shape.
    """
    import hashlib
    schema_str = (
        str(sorted(df.columns.tolist()))
        + str(sorted(df.dtypes.astype(str).tolist()))
        + str(df.shape[0])
    )
    return hashlib.sha256(schema_str.encode()).hexdigest()[:16]


def compute_data_fingerprint(df: pd.DataFrame, params: Optional[dict] = None) -> str:
    """
    Compute a content- and config-aware fingerprint of (df, params) for
    leak-free graph caching across CV folds, permutations, and configs.
    """
    import hashlib
    import json

    h = hashlib.sha256()
    h.update(str(df.columns.tolist()).encode("utf-8"))
    h.update(str(df.dtypes.astype(str).tolist()).encode("utf-8"))
    h.update(str(df.shape).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    h.update(row_hashes)
    if params:
        h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:24]
