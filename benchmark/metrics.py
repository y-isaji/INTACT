"""Metrics evaluated only at synthetic test positions."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.special import xlogy
from scipy.stats import pearsonr, spearmanr


CLIP_MIN = 1e-128


def _correlation(kind: str, actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if actual.size < 2 or np.ptp(actual) == 0 or np.ptp(predicted) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = pearsonr(actual, predicted).statistic if kind == "pearson" else (
            spearmanr(actual, predicted).statistic
        )
    return float(value) if np.isfinite(value) else None


def calculate_metrics(
    actual: np.ndarray, predicted: np.ndarray, test_mask: np.ndarray
) -> dict[str, float | None]:
    valid = test_mask & np.isfinite(actual) & np.isfinite(predicted)
    if valid.sum() != test_mask.sum() or not valid.any():
        raise ValueError("predictions must be finite at every synthetic test position")
    y_true = actual[valid].astype(np.float64)
    y_pred = predicted[valid].astype(np.float64)
    # Temporary safeguard required by the benchmark: clip negative predictions.
    idiv_pred = np.maximum(y_pred, CLIP_MIN)
    idiv = xlogy(y_true, y_true / idiv_pred) - y_true + idiv_pred
    return {
        "RMSE": float(np.sqrt(np.mean(np.square(y_true - y_pred)))),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "idiv": float(np.mean(idiv)),
        "pearson": _correlation("pearson", y_true, y_pred),
        "spearman": _correlation("spearman", y_true, y_pred),
    }
