"""Discrete-event Monte Carlo simulation of an M/E2/1/11 queue with balking and IG spend."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class DailyQueueStats:
    """Single-day simulation summary for the finite-buffer balking shop."""

    arrivals_accepted: int
    arrivals_balked: int
    revenue: float


@dataclass
class RevenueEstimate:
    """Comparison between direct Monte Carlo and factorized independent estimators."""

    arrival_rate: float
    n_days: int
    direct_mean: float
    direct_se: float
    product_mean: float
    product_se: float
    mean_clients: float
    mean_spend: float
    balk_rate: float


def sample_exponential(rate: float, rng: np.random.Generator) -> float:
    """Sample an Exponential(rate) random variable via inverse transform."""
    if rate <= 0.0:
        raise ValueError("rate must be positive")
    u = float(rng.random())
    # Guard log(0)
    return -np.log(max(1e-16, 1.0 - u)) / rate


def sample_inverse_gaussian(
    mu: float = 1.0,
    lam: float = 1.0,
    size: int | None = None,
    rng: np.random.Generator | None = None,
) -> float | np.ndarray:
    """Sample exact Inverse-Gaussian IG(mu, lam) draws via Michael-Schucany-Haas (1976).

    Satisfies E[X] = mu and Var(X) = mu^3 / lam.
    """
    if mu <= 0.0 or lam <= 0.0:
        raise ValueError("mu and lam must be strictly positive")
    rng = rng or np.random.default_rng()
    scalar = size is None
    y = rng.normal(size=1 if scalar else size)
    w = y**2
    root = np.sqrt(4.0 * mu * lam * w + (mu**2) * (w**2))
    x_minus = mu + (mu**2 * w - mu * root) / (2.0 * lam)
    x_plus = (mu**2) / np.maximum(x_minus, 1e-16)
    accept_prob = mu / (mu + x_minus)
    draw = np.where(rng.random(size=x_minus.shape) <= accept_prob, x_minus, x_plus)
    return float(draw[0]) if scalar else draw


def _generate_interarrivals(rate: float, horizon: float, rng: np.random.Generator) -> deque[float]:
    chunks: list[np.ndarray] = []
    elapsed = 0.0
    batch = max(64, int(1.3 * rate * horizon) + 32)
    while elapsed < horizon:
        dt = rng.exponential(1.0 / rate, size=batch)
        cs = elapsed + np.cumsum(dt)
        over = int(np.searchsorted(cs, horizon, side="left"))
        if over < len(dt):
            chunks.append(dt[:over])
            break
        chunks.append(dt)
        elapsed = float(cs[-1])
        batch = max(64, int(0.5 * rate * horizon) + 32)
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=float)
    return deque(arr.tolist())


def _generate_service_times(rate: float, horizon: float, rng: np.random.Generator) -> deque[float]:
    # Erlang-2(rate) per customer: Gamma(shape=2, scale=1/rate) == sum of two Exp(rate)
    chunks: list[np.ndarray] = []
    elapsed = 0.0
    batch = max(64, int(0.7 * rate * horizon) + 32)
    while elapsed < horizon:
        st = rng.gamma(shape=2.0, scale=1.0 / rate, size=batch)
        cs = elapsed + np.cumsum(st)
        over = int(np.searchsorted(cs, horizon, side="right")) + 1
        if over <= len(st):
            chunks.append(st[:over])
            break
        chunks.append(st)
        elapsed = float(cs[-1])
        batch = max(64, int(0.35 * rate * horizon) + 32)
    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=float)
    return deque(arr.tolist())


def simulate_balking_erlang2_day(
    arrival_rate: float,
    horizon: float = 600.0,
    spend_mu: float = 1.0,
    spend_lam: float = 1.0,
    soft_cap: int = 6,
    hard_cap: int = 11,
    rng: np.random.Generator | None = None,
) -> DailyQueueStats:
    """Simulate one closing-horizon day in an M/E2/1/11 queue with state-dependent balking.

    Customers join with probability 1 while queue length ``N_t < soft_cap``, with
    probability ``(hard_cap - N_t) / (soft_cap * (1 + N_t))`` for ``soft_cap <= N_t < hard_cap``,
    and balk otherwise. Clients present at closing time ``horizon`` are cleared at end of day.
    """
    if arrival_rate <= 0.0 or horizon <= 0.0:
        raise ValueError("arrival_rate and horizon must be strictly positive")
    rng = rng or np.random.default_rng()

    inter_arr = _generate_interarrivals(arrival_rate, horizon, rng)
    service = _generate_service_times(arrival_rate, horizon, rng)

    n_served = 0
    n_balked = 0
    n_in_system = 0

    while inter_arr or n_in_system > 0:
        if not inter_arr:
            # Clear remaining queued customers after closing
            n_served += n_in_system
            n_in_system = 0
            break
        if not service:
            service.append(sample_exponential(arrival_rate, rng) + sample_exponential(arrival_rate, rng))

        next_a = inter_arr[0]
        next_s = service[0]
        if n_in_system == 0 or next_a < next_s:
            # Next arrival occurs first (or queue is empty, server idles until arrival)
            arr_dt = inter_arr.popleft()
            if n_in_system > 0:
                service[0] -= arr_dt
            if n_in_system < soft_cap:
                n_in_system += 1
            elif n_in_system < hard_cap:
                accept_p = (hard_cap - n_in_system) / (soft_cap * (1.0 + n_in_system))
                if rng.random() < accept_p:
                    n_in_system += 1
                else:
                    n_balked += 1
            else:
                n_balked += 1
        else:
            serv_dt = service.popleft()
            inter_arr[0] -= serv_dt
            n_served += 1
            n_in_system -= 1

    revenue = float(
        np.sum(sample_inverse_gaussian(mu=spend_mu, lam=spend_lam, size=n_served, rng=rng))
        if n_served > 0
        else 0.0
    )
    return DailyQueueStats(
        arrivals_accepted=n_served,
        arrivals_balked=n_balked,
        revenue=revenue,
    )


def estimate_daily_revenue(
    arrival_rate: float,
    n_days: int = 200,
    horizon: float = 600.0,
    spend_mu: float = 1.0,
    spend_lam: float = 1.0,
    seed: int = 0,
) -> RevenueEstimate:
    """Compare direct daily revenue Monte Carlo against independent-factorization E[N]E[D]."""
    rng = np.random.default_rng(seed)
    counts = np.empty(n_days, dtype=float)
    balks = np.empty(n_days, dtype=float)
    revs = np.empty(n_days, dtype=float)

    for i in range(n_days):
        day = simulate_balking_erlang2_day(
            arrival_rate=arrival_rate,
            horizon=horizon,
            spend_mu=spend_mu,
            spend_lam=spend_lam,
            rng=rng,
        )
        counts[i] = day.arrivals_accepted
        balks[i] = day.arrivals_balked
        revs[i] = day.revenue

    total_draws = max(1, int(counts.sum()))
    spend_samples = sample_inverse_gaussian(mu=spend_mu, lam=spend_lam, size=total_draws, rng=rng)

    mean_n = float(counts.mean())
    var_n = float(counts.var(ddof=1))
    mean_d = float(spend_samples.mean())
    var_d = float(spend_samples.var(ddof=1))

    # Delta-method standard error for independent product E[N] * E[D]
    prod_var = (mean_d**2) * (var_n / n_days) + (mean_n**2) * (var_d / len(spend_samples))
    total_arr = counts.sum() + balks.sum()

    return RevenueEstimate(
        arrival_rate=arrival_rate,
        n_days=n_days,
        direct_mean=float(revs.mean()),
        direct_se=float(revs.std(ddof=1) / np.sqrt(n_days)),
        product_mean=mean_n * mean_d,
        product_se=float(np.sqrt(prod_var)),
        mean_clients=mean_n,
        mean_spend=mean_d,
        balk_rate=float(balks.sum() / max(1.0, total_arr)),
    )
