"""
Step 3 — Do-Calculus Approximation Engine
==========================================

Computes P(Y | do(Xi)) for each identifiable feature using the strategy
selected by the Identifiability Checker (Step 2).

Implements three estimators (Patent Claim 1, element c):
- Backdoor adjustment (stratification + weighted average)
- Frontdoor adjustment (two-stage regression)
- IPW (Inverse Probability Weighting) as fallback

Automatic estimator selection based on graph topology — no user
configuration required (key patent innovation).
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
    Estimates causal effects P(Y|do(X)) using auto-selected adjustment methods.

    Parameters
    ----------
    n_bootstrap : int, default=500
        Number of bootstrap resamples for confidence intervals.
    confidence_level : float, default=0.95
        Confidence level for bootstrap CIs.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(self, n_bootstrap: int = 500, confidence_level: float = 0.95,
                 random_state: int = 42):
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.random_state = random_state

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

        # Select estimator based on strategy
        if strategy == STRATEGY_BACKDOOR:
            estimator_fn = lambda d: self._backdoor_adjustment(d, feature, target, adj_set)
        elif strategy == STRATEGY_FRONTDOOR:
            estimator_fn = lambda d: self._frontdoor_adjustment(d, feature, target, adj_set)
        elif strategy == STRATEGY_IPW:
            estimator_fn = lambda d: self._ipw_estimate(d, feature, target, adj_set)
        else:
            return CausalEffectEstimate(feature=feature, effect_size=0.0,
                                        strategy_used=strategy, significant=False)

        # Point estimate
        try:
            effect = estimator_fn(data)
        except Exception as e:
            logger.warning(f"  Estimation failed for {feature}: {e}")
            return CausalEffectEstimate(feature=feature, effect_size=0.0,
                                        strategy_used=strategy, significant=False)

        # Bootstrap confidence intervals
        ci_lower, ci_upper, p_value = self._bootstrap_ci(data, estimator_fn)
        significant = not (ci_lower <= 0 <= ci_upper)

        return CausalEffectEstimate(
            feature=feature, effect_size=effect,
            ci_lower=ci_lower, ci_upper=ci_upper,
            strategy_used=strategy, p_value=p_value, significant=significant,
        )

    def _backdoor_adjustment(self, data: pd.DataFrame, feature: str,
                             target: str, adjustment_set: set) -> float:
        """
        Backdoor adjustment: E[Y|do(X)] via stratified estimation.
        ATE = E_Z[ E[Y|X=1,Z] - E[Y|X=0,Z] ]
        """
        df = data.copy()
        treatment = binarize_treatment(df[feature])
        y = df[target].values.astype(float)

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
        treatment = binarize_treatment(df[feature])
        y = df[target].values.astype(float)

        med_cols = [m for m in mediators if m in df.columns]
        if not med_cols:
            treated = y[treatment == 1]
            control = y[treatment == 0]
            return np.mean(treated) - np.mean(control) if len(treated) and len(control) else 0.0

        # Stage 1: Effect of X on M (using first mediator)
        mediator = med_cols[0]
        m = df[mediator].values.astype(float)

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
        treatment = binarize_treatment(df[feature]).values
        y = df[target].values.astype(float)

        cov_cols = [c for c in covariates if c in df.columns]
        if not cov_cols:
            treated = y[treatment == 1]
            control = y[treatment == 0]
            return np.mean(treated) - np.mean(control) if len(treated) and len(control) else 0.0

        # Estimate propensity scores using logistic regression
        from sklearn.linear_model import LogisticRegression
        X_prop = df[cov_cols].values.astype(float)

        # Handle NaN
        valid = ~(np.isnan(X_prop).any(axis=1) | np.isnan(y))
        X_prop = X_prop[valid]
        treatment_v = treatment[valid]
        y_v = y[valid]

        if len(np.unique(treatment_v)) < 2:
            return 0.0

        lr = LogisticRegression(max_iter=1000, random_state=self.random_state)
        lr.fit(X_prop, treatment_v)
        propensity = lr.predict_proba(X_prop)[:, 1]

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
            if detect_variable_type(series) == "continuous":
                binned = pd.qcut(series, q=min(5, series.nunique()),
                                 labels=False, duplicates="drop")
                strata_parts.append(binned.astype(str))
            else:
                strata_parts.append(series.astype(str))
        return strata_parts[0] if len(strata_parts) == 1 else \
            strata_parts[0].str.cat(strata_parts[1:], sep="_")

    def _bootstrap_ci(self, data: pd.DataFrame,
                      estimator_fn: Callable) -> tuple:
        """Compute bootstrap confidence intervals and p-value."""
        rng = np.random.RandomState(self.random_state)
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
