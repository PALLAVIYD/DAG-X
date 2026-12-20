"""
Step 3 — Do-Calculus Approximation Engine
==========================================

Computes P(Y | do(Xi)) for each identifiable feature using the strategy
selected by the Identifiability Checker (Step 2).

Implements backdoor-based causal effect estimators:
- Backdoor adjustment (stratification + weighted average)
- Frontdoor adjustment (two-stage regression)
- IPW (Inverse Probability Weighting) as fallback

Automatic estimator selection based on graph topology and variable types.
"""

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

from cfss.utils import (
    CausalEffectEstimate, IdentifiabilityResult,
    STRATEGY_BACKDOOR, STRATEGY_FRONTDOOR, STRATEGY_IPW,
    binarize_treatment, detect_variable_type, logger,
)


class DoCalculusEngine:
    """
    Estimates causal effects P(Y|do(X)) using auto-selected or explicit adjustment methods.

    Parameters
    ----------
    n_bootstrap : int, default=500
        Number of bootstrap resamples for confidence intervals.
    confidence_level : float, default=0.95
        Confidence level for bootstrap CIs.
    random_state : int or None, default=42
        Random seed for reproducibility.
    effect_estimator : {'auto', 'stratified', 'regression', 'ipw'}, default='auto'
        Estimator used for backdoor-identifiable features.
        'auto' uses stratified adjustment (legacy default);
        'stratified' uses quantile-stratified mean differences;
        'regression' uses OLS backdoor adjustment (Y ~ X + Z);
        'ipw' uses logistic propensity-score inverse probability weighting.
    use_bootstrap_ci : bool, default=True
        If True, compute bootstrap CIs and set `significant` from CI exclusion of zero.
        If False, skip bootstrapping and mark finite non-zero effects as significant.
    """

    VALID_ESTIMATORS = ("auto", "stratified", "regression", "ipw")

    def __init__(self, n_bootstrap: int = 500, confidence_level: float = 0.95,
                 random_state: Optional[int] = 42, effect_estimator: str = "auto",
                 use_bootstrap_ci: bool = True):
        if effect_estimator not in self.VALID_ESTIMATORS:
            raise ValueError(
                f"Unknown effect_estimator '{effect_estimator}'. "
                f"Choose from {self.VALID_ESTIMATORS}."
            )
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.random_state = random_state
        self.effect_estimator = effect_estimator
        self.use_bootstrap_ci = use_bootstrap_ci

    def estimate_all(self, data: pd.DataFrame,
                     identifiability_results: dict,
                     target: str) -> list:
        """Estimate causal effects for all identifiable features."""
        logger.info("Step 3: Estimating causal effects...")
        estimates = []
        for feature, id_result in identifiability_results.items():
            if not id_result.identifiable:
                continue
            est = self.estimate(data, feature, target, id_result)
            estimates.append(est)
            logger.info(f"  {feature}: ATE={est.effect_size:.4f} "
                        f"CI=[{est.ci_lower:.4f}, {est.ci_upper:.4f}] "
                        f"strategy={est.strategy_used}")
        logger.info(f"Step 3 complete: estimated effects for {len(estimates)} features.")
        return estimates

    def estimate(self, data: pd.DataFrame, feature: str, target: str,
                 id_result: IdentifiabilityResult) -> CausalEffectEstimate:
        """Estimate P(Y|do(feature)) using the strategy from identifiability check."""
        strategy = id_result.strategy
        adj_set = id_result.adjustment_set

        # Select estimator based on explicit choice or identifiability strategy
        if strategy == STRATEGY_BACKDOOR:
            if self.effect_estimator == "regression":
                estimator_fn = lambda d: self._regression_adjustment(d, feature, target, adj_set)
                used_strategy = "regression"
            elif self.effect_estimator == "ipw":
                estimator_fn = lambda d: self._ipw_estimate(d, feature, target, adj_set)
                used_strategy = "ipw"
            else:
                estimator_fn = lambda d: self._backdoor_adjustment(d, feature, target, adj_set)
                used_strategy = STRATEGY_BACKDOOR
        elif strategy == STRATEGY_FRONTDOOR:
            estimator_fn = lambda d: self._frontdoor_adjustment(d, feature, target, adj_set)
            used_strategy = STRATEGY_FRONTDOOR
        elif strategy == STRATEGY_IPW:
            estimator_fn = lambda d: self._ipw_estimate(d, feature, target, adj_set)
            used_strategy = STRATEGY_IPW
        else:
            return CausalEffectEstimate(feature=feature, effect_size=0.0,
                                        strategy_used=strategy, significant=False)

        # Point estimate
        try:
            effect = float(estimator_fn(data))
            if not np.isfinite(effect):
                effect = 0.0
        except Exception as e:
            logger.warning(f"  Estimation failed for {feature}: {e}")
            return CausalEffectEstimate(feature=feature, effect_size=0.0,
                                        strategy_used=used_strategy, significant=False)

        y_std = float(np.std(self._to_numeric_array(data[target])))
        if used_strategy == "regression":
            x_std = float(np.std(self._to_numeric_array(data[feature])))
            std_effect = abs(effect) * x_std / y_std if (x_std > 1e-12 and y_std > 1e-12) else 0.0
        else:
            std_effect = abs(effect) / y_std if y_std > 1e-12 else 0.0

        # Bootstrap confidence intervals (if enabled and n_bootstrap > 0)
        if not self.use_bootstrap_ci or self.n_bootstrap <= 0:
            significant = abs(effect) > 1e-12
            return CausalEffectEstimate(
                feature=feature, effect_size=effect,
                ci_lower=effect, ci_upper=effect,
                strategy_used=used_strategy, p_value=0.0 if significant else 1.0,
                significant=significant,
                standardized_effect=std_effect,
            )

        ci_lower, ci_upper, p_value = self._bootstrap_ci(data, estimator_fn)
        significant = not (ci_lower <= 0 <= ci_upper)

        return CausalEffectEstimate(
            feature=feature, effect_size=effect,
            ci_lower=ci_lower, ci_upper=ci_upper,
            strategy_used=used_strategy, p_value=p_value, significant=significant,
            standardized_effect=std_effect,
        )

    @staticmethod
    def _to_numeric_array(series: pd.Series) -> np.ndarray:
        """Convert a pandas Series (including categorical/object/bool) to float array."""
        if pd.api.types.is_numeric_dtype(series) and series.dtype != bool:
            return series.to_numpy(dtype=float)
        if series.dtype == bool:
            return series.astype(int).to_numpy(dtype=float)
        return pd.Categorical(series).codes.astype(float)

    def _regression_adjustment(self, data: pd.DataFrame, feature: str,
                               target: str, adjustment_set: set) -> float:
        """
        Parametric OLS backdoor adjustment: Y ~ X + Z.
        Returns the estimated causal slope/difference coefficient on X.
        """
        from sklearn.linear_model import LinearRegression

        x = self._to_numeric_array(data[feature])
        y = self._to_numeric_array(data[target])

        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0

        adj_cols = [c for c in adjustment_set if c in data.columns and c != feature and c != target]
        if adj_cols:
            Z = np.column_stack([self._to_numeric_array(data[c]) for c in adj_cols])
            X_design = np.column_stack([x, Z])
        else:
            X_design = x.reshape(-1, 1)

        reg = LinearRegression()
        reg.fit(X_design, y)
        return float(reg.coef_[0])

    def _backdoor_adjustment(self, data: pd.DataFrame, feature: str,
                             target: str, adjustment_set: set) -> float:
        """
        Backdoor adjustment: E[Y|do(X)] via stratified estimation.
        ATE = E_Z[ E[Y|X=1,Z] - E[Y|X=0,Z] ]
        """
        df = data.copy()
        treatment = binarize_treatment(pd.Series(self._to_numeric_array(df[feature]), index=df.index))
        y = self._to_numeric_array(df[target])

        if not adjustment_set:
            # No confounders — simple difference in means
            treated = y[treatment == 1]
            control = y[treatment == 0]
            if len(treated) == 0 or len(control) == 0:
                return 0.0
            return np.mean(treated) - np.mean(control)

        # Stratified estimation over adjustment set
        adj_cols = [c for c in adjustment_set if c in df.columns]
        if not adj_cols:
            treated = y[treatment == 1]
            control = y[treatment == 0]
            return np.mean(treated) - np.mean(control) if len(treated) and len(control) else 0.0

        # Create strata by binning adjustment variables
        strata = self._create_strata(df, adj_cols)
        unique_strata = strata.unique()

        weighted_effects = []
        weights = []
        for s in unique_strata:
            mask = strata == s
            t_mask = mask & (treatment == 1)
            c_mask = mask & (treatment == 0)
            if t_mask.sum() > 0 and c_mask.sum() > 0:
                effect_s = np.mean(y[t_mask]) - np.mean(y[c_mask])
                weight_s = mask.sum()
                weighted_effects.append(effect_s * weight_s)
                weights.append(weight_s)

        if not weights:
            return 0.0
        return sum(weighted_effects) / sum(weights)

    def _frontdoor_adjustment(self, data: pd.DataFrame, feature: str,
                              target: str, mediators: set) -> float:
        """
        Frontdoor adjustment: two-stage regression through mediators.
        P(Y|do(X)) = sum_M P(M|X) * sum_X' P(Y|M,X') * P(X')
        """
        df = data.copy()
        treatment = binarize_treatment(pd.Series(self._to_numeric_array(df[feature]), index=df.index))
        y = self._to_numeric_array(df[target])

        med_cols = [m for m in mediators if m in df.columns]
        if not med_cols:
            treated = y[treatment == 1]
            control = y[treatment == 0]
            return np.mean(treated) - np.mean(control) if len(treated) and len(control) else 0.0

        # Stage 1: Effect of X on M (using first mediator)
        mediator = med_cols[0]
        m = self._to_numeric_array(df[mediator])

        # E[M | X=1] - E[M | X=0]
        m_treated = m[treatment == 1]
        m_control = m[treatment == 0]
        if len(m_treated) == 0 or len(m_control) == 0:
            return 0.0
        effect_x_on_m = np.mean(m_treated) - np.mean(m_control)

        # Stage 2: Effect of M on Y (adjusting for X)
        from sklearn.linear_model import LinearRegression
        reg = LinearRegression()
        X_reg = np.column_stack([m, treatment.values])
        reg.fit(X_reg, y)
        effect_m_on_y = reg.coef_[0]  # coefficient of mediator

        # Frontdoor ATE = effect_x_on_m * effect_m_on_y
        return effect_x_on_m * effect_m_on_y

    def _ipw_estimate(self, data: pd.DataFrame, feature: str,
                      target: str, covariates: set) -> float:
        """
        Inverse Probability Weighting (IPW) estimate.
        ATE = E[Y*T/e(X)] - E[Y*(1-T)/(1-e(X))]
        where e(X) = P(T=1|X) is the propensity score.
        """
        df = data.copy()
        treatment = binarize_treatment(pd.Series(self._to_numeric_array(df[feature]), index=df.index)).values
        y = self._to_numeric_array(df[target])

        cov_cols = [c for c in covariates if c in df.columns]
        if not cov_cols:
            treated = y[treatment == 1]
            control = y[treatment == 0]
            return np.mean(treated) - np.mean(control) if len(treated) and len(control) else 0.0

        # Estimate propensity scores using logistic regression
        from sklearn.linear_model import LogisticRegression
        X_prop = np.column_stack([self._to_numeric_array(df[c]) for c in cov_cols])

        # Handle NaN
        valid = ~(np.isnan(X_prop).any(axis=1) | np.isnan(y))
        X_prop = X_prop[valid]
        treatment_v = treatment[valid]
        y_v = y[valid]

        if len(np.unique(treatment_v)) < 2:
            return 0.0

        from sklearn.preprocessing import StandardScaler
        lr = LogisticRegression(max_iter=1000, random_state=self.random_state)
        X_prop_sc = StandardScaler().fit_transform(X_prop)
        lr.fit(X_prop_sc, treatment_v)
        propensity = lr.predict_proba(X_prop_sc)[:, 1]

        # Clip propensity to avoid division by zero
        propensity = np.clip(propensity, 0.01, 0.99)

        # IPW estimator
        ate_treated = np.mean(y_v * treatment_v / propensity)
        ate_control = np.mean(y_v * (1 - treatment_v) / (1 - propensity))
        return ate_treated - ate_control

    def _create_strata(self, df: pd.DataFrame, adj_cols: list) -> pd.Series:
        """Create strata by combining adjustment variables into groups."""
        strata_parts = []
        for col in adj_cols:
            series = df[col]
            if series.nunique(dropna=True) <= 1:
                strata_parts.append(pd.Series("0", index=df.index))
            elif detect_variable_type(series) == "continuous":
                try:
                    binned = pd.qcut(series, q=min(5, series.nunique()),
                                     labels=False, duplicates="drop")
                    strata_parts.append(binned.fillna(0).astype(int).astype(str))
                except Exception:
                    strata_parts.append(pd.Series("0", index=df.index))
            else:
                strata_parts.append(series.astype(str))
        return strata_parts[0] if len(strata_parts) == 1 else \
            strata_parts[0].str.cat(strata_parts[1:], sep="_")

    def _bootstrap_ci(self, data: pd.DataFrame,
                      estimator_fn: Callable) -> tuple:
        """Compute bootstrap confidence intervals and p-value."""
        from sklearn.utils import check_random_state
        rng = check_random_state(self.random_state)
        n = len(data)
        boot_estimates = []

        for _ in range(self.n_bootstrap):
            idx = rng.choice(n, size=n, replace=True)
            boot_data = data.iloc[idx].reset_index(drop=True)
            try:
                est = estimator_fn(boot_data)
                if np.isfinite(est):
                    boot_estimates.append(est)
            except Exception:
                continue

        if len(boot_estimates) < 10:
            return -1.0, 1.0, 1.0  # Not enough bootstrap samples

        boot_arr = np.array(boot_estimates)
        alpha = 1 - self.confidence_level
        ci_lower = np.percentile(boot_arr, 100 * alpha / 2)
        ci_upper = np.percentile(boot_arr, 100 * (1 - alpha / 2))

        # Two-sided p-value: proportion of bootstrap samples crossing zero
        p_value = 2 * min(np.mean(boot_arr <= 0), np.mean(boot_arr >= 0))
        p_value = min(p_value, 1.0)

        return ci_lower, ci_upper, p_value
