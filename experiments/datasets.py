"""
Dataset loaders, synthetic SCM generators, and leak-free fold preprocessing
for Phase 2 benchmarks.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    fetch_california_housing,
    fetch_openml,
    load_breast_cancer,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

CACHE_DIR = Path(__file__).resolve().parent / "data_cache"

PGMPY_TARGETS = {
    "asia": "either",
    "sachs": "Mek",
    "child": "HypoxiaInO2",
    "insurance": "Accident",
    "alarm": "CATECHOL",
}

HEART_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

HEART_SITES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def _ensure_cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def load_pgmpy_benchmark(
    name: str, n_samples: int = 1000, seed: int = 42
) -> Dict:
    """
    Sample data from a pgmpy Bayesian network and return (X, y, true_parents, true_mb).
    Falls back to synthetic random DAG if model loading fails.
    """
    try:
        try:
            from pgmpy.example_models import load_model
            model = load_model(f"bnlearn/{name}")
        except Exception:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from pgmpy.utils import get_example_model
                model = get_example_model(name)

        target = PGMPY_TARGETS.get(name)
        if target is None or target not in model.nodes():
            cands = sorted(
                model.nodes(),
                key=lambda n: (len(model.get_parents(n)), len(model.get_markov_blanket(n))),
                reverse=True,
            )
            target = cands[0]

        true_parents = set(model.get_parents(target))
        true_mb = set(model.get_markov_blanket(target)) - {target}

        df = model.simulate(n_samples=n_samples, seed=seed, show_progress=False)
        for col in df.columns:
            df[col] = pd.Categorical(df[col]).codes.astype(int)

        X = df.drop(columns=[target]).reset_index(drop=True)
        y = df[target].reset_index(drop=True)
        y.name = target
        return {
            "name": name,
            "X": X,
            "y": y,
            "target": target,
            "true_parents": true_parents,
            "true_mb": true_mb,
            "source": "pgmpy",
        }
    except Exception as exc:
        warnings.warn(f"pgmpy load failed for {name} ({exc}); falling back to synthetic SCM.")
        synth = generate_synthetic_scm(
            n_nodes=20,
            n_samples=n_samples,
            mechanism="linear_gaussian",
            confounding_strength=0.8,
            seed=seed,
        )
        synth["name"] = f"{name}_fallback"
        return synth


def generate_synthetic_scm(
    n_nodes: int = 20,
    n_samples: int = 1000,
    mechanism: str = "linear_gaussian",
    confounding_strength: float = 1.0,
    seed: int = 42,
    intervene_spurious_test: bool = False,
    fixed_true_coefs: Optional[Dict[str, float]] = None,
    fixed_y_std: Optional[float] = None,
) -> Dict:
    """
    Generate a random SCM with:
    - True direct causal parents of Y
    - Observed confounders (Z -> X_true, Z -> Y)
    - Hidden/latent confounders U (not in X!) causing spurious correlations (U -> X_spur, U -> Y)
    - Reverse-causal features (Y -> X_rev)
    - Independent noise features
    """
    rng = np.random.RandomState(seed)

    # Allocate roles cleanly based on n_nodes
    n_true = max(2, min(4, n_nodes // 5))
    n_obs_conf = max(1, min(3, n_nodes // 6))
    n_spur = max(2, min(4, n_nodes // 5))
    n_rev = max(1, min(3, n_nodes // 6))
    n_noise = max(1, n_nodes - 1 - n_true - n_obs_conf - n_spur - n_rev)

    def _f(arr: np.ndarray) -> np.ndarray:
        if mechanism == "nonlinear":
            return np.tanh(arr) + 0.25 * (arr ** 2 - 1.0)
        return arr

    # Observed confounders
    Z_dict = {f"Z{i}": rng.normal(0, 1, n_samples) for i in range(n_obs_conf)}
    # Latent confounder (dropped from observed X)
    U = rng.normal(0, 1, n_samples)

    # True causes (some confounded by Z0)
    X_true = {}
    true_coefs = {}
    for i in range(n_true):
        parent_z = 0.6 * Z_dict["Z0"] if (i == 0 and n_obs_conf > 0) else 0.0
        X_true[f"X_true{i}"] = parent_z + rng.normal(0, 0.8, n_samples)
        if fixed_true_coefs is not None and f"X_true{i}" in fixed_true_coefs:
            true_coefs[f"X_true{i}"] = fixed_true_coefs[f"X_true{i}"]
        else:
            true_coefs[f"X_true{i}"] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.3))

    # Target Y
    Y = np.zeros(n_samples)
    for k, vals in X_true.items():
        Y += true_coefs[k] * _f(vals)
    for k, vals in Z_dict.items():
        Y += 0.6 * _f(vals)
    Y += confounding_strength * _f(U)
    Y += rng.normal(0, 0.4, n_samples)

    # Spurious features caused solely by latent U (not causing Y)
    X_spur = {}
    spur_sd = np.sqrt((confounding_strength * 1.2) ** 2 + 0.3 ** 2)
    for i in range(n_spur):
        if intervene_spurious_test:
            # Do-intervention on X_spur breaks confounding link U -> X_spur while preserving marginal scale
            X_spur[f"X_spur{i}"] = rng.normal(0, spur_sd, n_samples)
        else:
            X_spur[f"X_spur{i}"] = (
                confounding_strength * 1.2 * _f(U) + rng.normal(0, 0.3, n_samples)
            )

    # Reverse causal features (caused by Y, with realistic noise scaled to std(Y))
    y_std = fixed_y_std if fixed_y_std is not None else max(float(np.std(_f(Y))), 1.0)
    X_rev = {}
    for i in range(n_rev):
        if intervene_spurious_test:
            # Under interventional shift on non-causal proxies, also sever reverse proxies
            X_rev[f"X_rev{i}"] = rng.normal(0, y_std, n_samples)
        else:
            X_rev[f"X_rev{i}"] = 0.4 * _f(Y) + rng.normal(0, y_std, n_samples)

    # Noise features
    X_noise = {f"X_noise{i}": rng.normal(0, 1, n_samples) for i in range(n_noise)}

    data_dict = {}
    data_dict.update(X_true)
    data_dict.update(Z_dict)
    data_dict.update(X_spur)
    data_dict.update(X_rev)
    data_dict.update(X_noise)

    X = pd.DataFrame(data_dict)
    y = pd.Series(Y, name="Y")

    true_parents = set(X_true.keys()) | set(Z_dict.keys())
    true_mb = true_parents | set(X_rev.keys())

    return {
        "name": f"synth_{mechanism}_p{n_nodes}_c{confounding_strength}",
        "X": X,
        "y": y,
        "target": "Y",
        "true_parents": true_parents,
        "true_mb": true_mb,
        "true_direct_causes": set(X_true.keys()),
        "spurious_features": set(X_spur.keys()),
        "reverse_features": set(X_rev.keys()),
        "true_coefs": true_coefs,
        "y_std": y_std,
        "source": "synthetic",
    }


def generate_interventional_shift_pair(
    n_nodes: int = 20,
    n_samples: int = 1000,
    mechanism: str = "linear_gaussian",
    confounding_strength: float = 1.5,
    seed: int = 42,
) -> Tuple[Dict, Dict]:
    """Generate (train, intervened_test) pair sharing identical structural parameters."""
    tr = generate_synthetic_scm(
        n_nodes=n_nodes,
        n_samples=n_samples,
        mechanism=mechanism,
        confounding_strength=confounding_strength,
        seed=seed,
        intervene_spurious_test=False,
    )
    te = generate_synthetic_scm(
        n_nodes=n_nodes,
        n_samples=n_samples,
        mechanism=mechanism,
        confounding_strength=confounding_strength,
        seed=seed + 1000,
        intervene_spurious_test=True,
        fixed_true_coefs=tr["true_coefs"],
        fixed_y_std=tr["y_std"],
    )
    return tr, te


def load_heart_disease_sites() -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Load all 4 UCI Heart Disease sites with local CSV caching."""
    cache = _ensure_cache_dir()
    base_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    sites = {}
    for site, fname in HEART_SITES.items():
        local_path = cache / f"heart_{site}.csv"
        if local_path.exists():
            df = pd.read_csv(local_path)
        else:
            df = pd.read_csv(base_url + fname, names=HEART_COLS, na_values="?")
            df.to_csv(local_path, index=False)

        y = (df["num"] > 0).astype(int)
        y.name = "heart_disease"
        X = df.drop(columns=["num"])
        sites[site] = (X, y)
    return sites


def load_real_dataset(
    name: str, subsample_max: Optional[int] = 2500, seed: int = 42
) -> Dict:
    """
    Load one of the 6 real benchmark datasets with local caching.
    Returns dict with keys: name, X, y, task_type ('classification' or 'regression').
    """
    cache = _ensure_cache_dir()
    cache_file = cache / f"real_{name}.pkl"

    if name == "heart_cleveland":
        sites = load_heart_disease_sites()
        X, y = sites["cleveland"]
        return {"name": name, "X": X, "y": y, "task_type": "classification"}

    if cache_file.exists():
        obj = pd.read_pickle(cache_file)
        X, y, task_type = obj["X"], obj["y"], obj["task_type"]
    else:
        if name == "breast_cancer":
            ds = load_breast_cancer(as_frame=True)
            X, y = ds.data.copy(), ds.target.copy()
            y.name = "target"
            task_type = "classification"
        elif name == "california_housing":
            ds = fetch_california_housing(as_frame=True)
            X, y = ds.data.copy(), ds.target.copy()
            y.name = "MedHouseVal"
            task_type = "regression"
        elif name == "german_credit":
            ds = fetch_openml("credit-g", version=1, as_frame=True)
            X = ds.data.copy()
            y = (ds.target.astype(str) == "good").astype(int)
            y.name = "credit_good"
            task_type = "classification"
        elif name == "pima_diabetes":
            ds = fetch_openml("diabetes", version=1, as_frame=True)
            X = ds.data.copy()
            y = (ds.target.astype(str) == "tested_positive").astype(int)
            y.name = "diabetes"
            task_type = "classification"
        elif name == "adult":
            ds = fetch_openml("adult", version=2, as_frame=True)
            X = ds.data.copy()
            y = (ds.target.astype(str).str.contains(">50K")).astype(int)
            y.name = "income_gt50k"
            task_type = "classification"
        else:
            raise ValueError(f"Unknown dataset: {name}")

        pd.to_pickle({"X": X, "y": y, "task_type": task_type}, cache_file)

    if subsample_max is not None and len(X) > subsample_max:
        rng = np.random.RandomState(seed)
        if task_type == "classification":
            # Stratified subsample
            idx_list = []
            for cls_val, grp in y.groupby(y):
                take = max(1, int(round(subsample_max * len(grp) / len(y))))
                idx_list.extend(rng.choice(grp.index.to_numpy(), size=min(take, len(grp)), replace=False))
            idx = np.array(idx_list[:subsample_max])
        else:
            idx = rng.choice(X.index.to_numpy(), size=subsample_max, replace=False)
        idx = np.sort(idx)
        X = X.loc[idx].reset_index(drop=True)
        y = y.loc[idx].reset_index(drop=True)

    return {"name": name, "X": X, "y": y, "task_type": task_type}


def preprocess_fold(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit imputer + ordinal encoder strictly on X_train and transform both X_train and X_test.
    Prevents all train/test data leakage.
    """
    cat_cols = [
        c for c in X_train.columns
        if X_train[c].dtype.name in ("category", "object", "string", "bool")
    ]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    X_tr = X_train.copy()
    X_te = X_test.copy()

    if num_cols:
        # Handle columns that are entirely NaN in X_train safely
        all_nan_num = [c for c in num_cols if X_tr[c].isna().all()]
        valid_num = [c for c in num_cols if c not in all_nan_num]
        for c in all_nan_num:
            X_tr[c] = 0.0
            X_te[c] = 0.0
        if valid_num:
            num_imp = SimpleImputer(strategy="median")
            X_tr[valid_num] = num_imp.fit_transform(X_tr[valid_num])
            X_te[valid_num] = num_imp.transform(X_te[valid_num])

    if cat_cols:
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        X_tr_cat = X_tr[cat_cols].astype(object)
        X_te_cat = X_te[cat_cols].astype(object)
        X_tr[cat_cols] = cat_pipe.fit_transform(X_tr_cat)
        X_te[cat_cols] = cat_pipe.transform(X_te_cat)

    for c in X_tr.columns:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce").fillna(0.0).astype(float)
        X_te[c] = pd.to_numeric(X_te[c], errors="coerce").fillna(0.0).astype(float)

    return X_tr.reset_index(drop=True), X_te.reset_index(drop=True)


def make_covariate_shift_split(
    name: str, X: pd.DataFrame, y: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    """Create a domain/subgroup covariate-shift split for a real dataset."""
    if name == "adult":
        mask = pd.to_numeric(X["age"], errors="coerce") <= 35
        desc = "age<=35 -> age>35"
    elif name == "german_credit":
        mask = pd.to_numeric(X["age"], errors="coerce") <= 32
        desc = "age<=32 -> age>32"
    elif name == "pima_diabetes":
        mask = pd.to_numeric(X["age"], errors="coerce") <= 29
        desc = "age<=29 -> age>29"
    elif name == "california_housing":
        mask = pd.to_numeric(X["Latitude"], errors="coerce") <= 34.5
        desc = "Lat<=34.5 (South) -> Lat>34.5 (North)"
    elif name == "breast_cancer":
        med = pd.to_numeric(X["mean radius"], errors="coerce").median()
        mask = pd.to_numeric(X["mean radius"], errors="coerce") <= med
        desc = "mean_radius<=med -> >med"
    else:
        med = pd.to_numeric(X.iloc[:, 0], errors="coerce").median()
        mask = pd.to_numeric(X.iloc[:, 0], errors="coerce") <= med
        desc = f"{X.columns[0]}<=med -> >med"

    # Guard against degenerate splits
    if mask.sum() < 40 or (~mask).sum() < 40:
        med = pd.to_numeric(X.iloc[:, 0], errors="coerce").median()
        mask = pd.to_numeric(X.iloc[:, 0], errors="coerce") <= med
        desc = f"{X.columns[0]}<=med -> >med"

    return (
        X.loc[mask].reset_index(drop=True),
        X.loc[~mask].reset_index(drop=True),
        y.loc[mask].reset_index(drop=True),
        y.loc[~mask].reset_index(drop=True),
        desc,
    )
