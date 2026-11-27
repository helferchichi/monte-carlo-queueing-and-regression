"""Unit tests for Monte Carlo queueing, OLS diagnostics, and hypothesis testing."""

import numpy as np

from mc_stats import (
    binomial_tail_risk,
    estimate_daily_revenue,
    fit_ols,
    load_galton_cm,
    normal_location_risk_tradeoff,
    polynomial_quadratic_features,
    sample_inverse_gaussian,
    simulate_balking_erlang2_day,
    simulate_ztest_pvalues,
    standardize_features,
)


def test_inverse_gaussian_moments_and_queue_consistency() -> None:
    rng = np.random.default_rng(42)
    mu, lam = 2.4, 3.6
    draws = sample_inverse_gaussian(mu=mu, lam=lam, size=50_000, rng=rng)
    assert isinstance(draws, np.ndarray)
    assert np.all(draws > 0.0)
    assert np.isclose(draws.mean(), mu, rtol=0.02)
    assert np.isclose(draws.var(), (mu**3) / lam, rtol=0.05)

    d1 = simulate_balking_erlang2_day(arrival_rate=4.0, rng=np.random.default_rng(7))
    d2 = simulate_balking_erlang2_day(arrival_rate=4.0, rng=np.random.default_rng(7))
    assert d1 == d2
    assert d1.arrivals_accepted > 0

    est = estimate_daily_revenue(arrival_rate=5.0, n_days=150, seed=10)
    assert abs(est.direct_mean - est.product_mean) <= 3.5 * (est.direct_se + est.product_se)


def test_ols_galton_forward_inverse_identity_and_quadratic_features() -> None:
    df = load_galton_cm()
    assert len(df) == 898
    assert not df.isnull().any().any()

    # Exact standardization has sample std == 1.0 (fixing original std**2 bug)
    z = standardize_features(df[["Father", "Mother"]].to_numpy())
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(z.std(axis=0, ddof=1), 1.0, atol=1e-10)

    mid = df["MidParent"].to_numpy()
    height = df["Height"].to_numpy()
    X_fwd = np.column_stack([np.ones(len(df)), mid])
    res_fwd = fit_ols(X_fwd, height)
    X_inv = np.column_stack([np.ones(len(df)), height])
    res_inv = fit_ols(X_inv, mid)

    # TP1 Questions 18-19: slope_inv = (var_x / var_y) * slope_fwd
    ratio_var = mid.var() / height.var()
    assert np.isclose(res_inv.beta[1], ratio_var * res_fwd.beta[1], atol=1e-10)
    assert np.isclose(res_fwd.sigma_hat**2 * res_fwd.df_resid, float(res_fwd.residuals @ res_fwd.residuals))

    # Compact quadratic features remove redundant cross terms
    quad = polynomial_quadratic_features(df[["Father", "Mother"]].to_numpy(), compact=True)
    assert quad.shape == (898, 3)


def test_hypothesis_risk_monotonicity_and_h0_uniformity() -> None:
    thetas = np.linspace(0.1, 0.9, 9)
    upper = binomial_tail_risk(thetas, n_trials=40, cutoff=22, direction="upper")
    assert np.all(np.diff(upper) > 0.0)

    alpha, beta = normal_location_risk_tradeoff(np.linspace(-2.0, 3.0, 20), alt_mean=1.0)
    assert np.all(np.diff(alpha) < 0.0)
    assert np.all(np.diff(beta) > 0.0)

    pvals_h0 = simulate_ztest_pvalues(theta=0.0, n_samples=200, n_experiments=3000, seed=1)
    assert np.isclose(pvals_h0.mean(), 0.5, atol=0.025)
    pvals_h1 = simulate_ztest_pvalues(theta=0.35, n_samples=50, n_experiments=1000, seed=2)
    assert pvals_h1.mean() < 0.05
