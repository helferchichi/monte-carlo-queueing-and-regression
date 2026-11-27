"""Closed-form OLS regression, diagnostic metrics, and Galton dataset loader."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class OLSResult:
    """Estimated coefficients, standard errors, residuals, and leverage scores."""

    beta: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    sigma_hat: float
    standard_errors: np.ndarray
    r2: float
    leverage: np.ndarray
    df_resid: int


def standardize_features(X: np.ndarray) -> np.ndarray:
    """Zero-mean unit-variance column standardization using sample std (ddof=1)."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, ddof=1, keepdims=True)
    safe_std = np.where(std > 1e-12, std, 1.0)
    return (X - mean) / safe_std


def fit_ols(X: np.ndarray, y: np.ndarray, standardize: bool = False) -> OLSResult:
    """Fit ordinary least squares ``y = X beta + eps`` via pseudoinverse/QR."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if X_arr.ndim != 2 or X_arr.shape[0] != len(y_arr):
        raise ValueError("Design matrix X and response y have incompatible shapes")

    design = standardize_features(X_arr) if standardize else X_arr
    n, d = design.shape
    rank = int(np.linalg.matrix_rank(design))
    df_resid = max(1, n - rank)

    beta = np.linalg.pinv(design) @ y_arr
    fitted = design @ beta
    residuals = y_arr - fitted

    rss = float(residuals @ residuals)
    sigma2 = rss / df_resid
    xtx_inv = np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.maximum(0.0, sigma2 * np.diag(xtx_inv)))
    leverage = np.sum((design @ xtx_inv) * design, axis=1)

    tss = float(np.sum((y_arr - y_arr.mean()) ** 2))
    r2 = 1.0 - rss / tss if tss > 1e-12 else 1.0

    return OLSResult(
        beta=beta,
        fitted=fitted,
        residuals=residuals,
        sigma_hat=float(np.sqrt(sigma2)),
        standard_errors=se,
        r2=float(r2),
        leverage=leverage,
        df_resid=df_resid,
    )


def polynomial_quadratic_features(X: np.ndarray, compact: bool = True) -> np.ndarray:
    """Expand feature rows into quadratic interactions ``x_i * x_j``.

    When ``compact=True``, returns unique upper-triangular products ``d*(d+1)/2``
    to avoid duplicate symmetric cross terms.
    """
    X = np.asarray(X, dtype=float)
    _, d = X.shape
    if compact:
        cols = [X[:, j] * X[:, k] for j in range(d) for k in range(j, d)]
    else:
        cols = [X[:, j] * X[:, k] for j in range(d) for k in range(d)]
    return np.column_stack(cols)


def load_galton_cm(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the 1886 Galton height dataset converted to centimeters.

    Adds ``MidParent = 0.5 * (Father + 1.08 * Mother)`` in centimeters.
    """
    if data_path is None:
        data_path = Path(__file__).resolve().parents[2] / "data" / "Galton.txt"
    df = pd.read_csv(data_path, delimiter="\t")
    for col in ("Father", "Mother", "Height"):
        df[col] = np.round(df[col] * 2.54, 1)
    df["MidParent"] = 0.5 * (df["Father"] + 1.08 * df["Mother"])
    return df
