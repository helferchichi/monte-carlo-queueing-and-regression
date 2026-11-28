# Monte Carlo Queueing, OLS Diagnostics & Hypothesis Testing

Clean Python package, unit tests, and reproducible notebooks built from M1 Statistics coursework (`2019–2020`, ENSAE / Université Paris-Saclay).

## Modules & Methods

1. **Stochastic Queueing & Inverse-Gaussian Revenue (`mc_stats.queueing`)**
   - Discrete-event simulation of a 600-minute single-server system with Poisson arrivals, **Erlang-2 ($E_2$) service times**, finite buffer capacity ($11$), and **state-dependent balking** probability $p(N_t) = \frac{11 - N_t}{6(1 + N_t)}$ for $6 \le N_t < 11$.
   - Exact **Michael–Schucany–Haas (1976)** Inverse-Gaussian $\mathrm{IG}(\mu, \lambda)$ per-customer spending sampler.
   - Comparison between direct daily-revenue Monte Carlo and variance-reduced factorized estimation $\widehat{\mathbb{E}}[N_{\text{clients}}] \widehat{\mathbb{E}}[\text{Spend}]$.

2. **Ordinary Least Squares & Galton Regression Diagnostics (`mc_stats.regression`)**
   - Exact closed-form OLS estimation with unbiased variance estimation ($\hat{\sigma}^2 = \|\hat{\varepsilon}\|^2 / (n - \mathrm{rank}(X))$), hat-matrix leverage, and symmetric/compact quadratic interaction features.
   - Empirical analysis on Francis Galton's 1886 family-height dataset (`data/Galton.txt`, $n=898$ adult children across 197 families), testing no-intercept vs affine fits, forward/inverse slope identities, and Q–Q residual normality diagnostics.

3. **Hypothesis Testing Risk & $p$-Value Calibration (`mc_stats.hypothesis`)**
   - Power monotonicity of binomial tail tests $\theta \mapsto \mathbb{P}_\theta(S_n \ge c)$, normal-location Type-I vs Type-II error trade-offs ($\alpha$ vs $\beta$), and Monte Carlo verification of $p$-value uniformity under $H_0$ vs concentration under $H_1$.

## Repository Structure

```text
monte-carlo-queueing-and-regression/
├── data/
│   └── Galton.txt
├── notebooks/
│   ├── 01_monte_carlo_queueing_revenue.ipynb  # M/E2/1/11 queue, IG(mu, lam) check, direct vs factorized MC
│   └── 02_ols_galton_and_hypothesis_risk.ipynb # Galton OLS diagnostics, quadratic features & testing risks
├── src/mc_stats/
│   ├── hypothesis.py
│   ├── queueing.py
│   └── regression.py
├── tests/
│   └── test_mc_stats.py
├── pyproject.toml
└── requirements.txt
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -v
```
