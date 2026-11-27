"""Monte Carlo Queueing, OLS Regression Diagnostics, and Hypothesis Testing."""

from .hypothesis import (
    binomial_tail_risk,
    normal_location_risk_tradeoff,
    simulate_ztest_pvalues,
)
from .queueing import (
    DailyQueueStats,
    RevenueEstimate,
    estimate_daily_revenue,
    sample_inverse_gaussian,
    simulate_balking_erlang2_day,
)
from .regression import (
    OLSResult,
    fit_ols,
    load_galton_cm,
    polynomial_quadratic_features,
    standardize_features,
)

__all__ = [
    "DailyQueueStats",
    "OLSResult",
    "RevenueEstimate",
    "binomial_tail_risk",
    "estimate_daily_revenue",
    "fit_ols",
    "load_galton_cm",
    "normal_location_risk_tradeoff",
    "polynomial_quadratic_features",
    "sample_inverse_gaussian",
    "simulate_balking_erlang2_day",
    "simulate_ztest_pvalues",
    "standardize_features",
]
