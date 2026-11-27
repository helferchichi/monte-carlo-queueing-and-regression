"""Hypothesis testing risk curves and p-value calibration diagnostics."""

import numpy as np
from scipy import stats


def binomial_tail_risk(
    thetas: np.ndarray,
    n_trials: int,
    cutoff: int,
    direction: str = "upper",
) -> np.ndarray:
    """Compute binomial tail probabilities P_theta(S_n >= cutoff) or P_theta(S_n < cutoff)."""
    thetas = np.asarray(thetas, dtype=float)
    if direction == "upper":
        return np.asarray(stats.binom.sf(cutoff - 1, n_trials, thetas), dtype=float)
    if direction == "lower":
        return np.asarray(stats.binom.cdf(cutoff - 1, n_trials, thetas), dtype=float)
    raise ValueError(f"Unsupported direction: {direction!r}")


def normal_location_risk_tradeoff(
    thresholds: np.ndarray,
    alt_mean: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Type-I error alpha(c) under N(0,1) vs Type-II error beta(c) under N(alt_mean,1)."""
    thresholds = np.asarray(thresholds, dtype=float)
    type1 = np.asarray(stats.norm.sf(thresholds, loc=0.0, scale=1.0), dtype=float)
    type2 = np.asarray(stats.norm.cdf(thresholds, loc=alt_mean, scale=1.0), dtype=float)
    return type1, type2


def simulate_ztest_pvalues(
    theta: float,
    n_samples: int,
    n_experiments: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Simulate one-sided right-tail z-test p-values ``1 - Phi(sqrt(n) X_bar)``."""
    rng = np.random.default_rng(seed)
    draws = rng.normal(loc=theta, scale=1.0, size=(n_experiments, n_samples))
    z_stats = np.sqrt(n_samples) * draws.mean(axis=1)
    return np.asarray(stats.norm.sf(z_stats), dtype=float)
