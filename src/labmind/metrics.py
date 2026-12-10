"""Classification metrics in plain NumPy (no scikit-learn needed), including the
figures of merit high-energy physics uses alongside the ROC AUC.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _as_bool(y: Any) -> np.ndarray:
    y = np.asarray(y).ravel()
    if y.dtype != bool:
        y = y > 0.5
    return y


def _ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties replaced by their average rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = xs.size
    bounds = np.concatenate(([0], np.nonzero(np.diff(xs))[0] + 1, [n]))
    starts, ends = bounds[:-1], bounds[1:]
    avg = (starts + ends + 1) / 2.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def roc_auc(y_true: Any, scores: Any) -> float:
    """Area under the ROC curve (Mann-Whitney U), exact with tied scores."""
    y = _as_bool(y_true)
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.size != s.size:
        raise ValueError("y_true and scores differ in length")
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _ranks(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(y_true: Any, scores: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(fpr, tpr, thresholds)`` at each distinct score, thresholds descending."""
    y = _as_bool(y_true)
    s = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.nonzero(np.diff(s_sorted))[0]
    idx = np.concatenate((distinct, [y_sorted.size - 1]))
    tps = np.cumsum(y_sorted)[idx].astype(np.float64)
    fps = (idx + 1) - tps
    n_pos = y.sum()
    n_neg = y.size - n_pos
    tpr = np.concatenate(([0.0], tps / max(n_pos, 1)))
    fpr = np.concatenate(([0.0], fps / max(n_neg, 1)))
    thresholds = np.concatenate(([np.inf], s_sorted[idx]))
    return fpr, tpr, thresholds


def signal_efficiency_at(y_true: Any, scores: Any, background_efficiency: float) -> float:
    """Signal efficiency (TPR) at a fixed background efficiency (FPR)."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(background_efficiency, fpr, tpr))


def background_rejection_at(y_true: Any, scores: Any, signal_efficiency: float) -> float:
    """Background rejection (1 - FPR) at a fixed signal efficiency (TPR)."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(1.0 - np.interp(signal_efficiency, tpr, fpr))


def accuracy(y_true: Any, probs: Any, threshold: float = 0.5) -> float:
    y = _as_bool(y_true)
    p = np.asarray(probs, dtype=np.float64).ravel()
    return float(np.mean((p >= threshold) == y))


def log_loss(y_true: Any, probs: Any, eps: float = 1e-7) -> float:
    y = _as_bool(y_true).astype(np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def asimov_significance(s: Any, b: Any, sigma_b: Any = 0.0) -> np.ndarray:
    """Median discovery significance Z_A for s signal over b background events.

    The Asimov approximation for a counting experiment, from the
    profile-likelihood framework of Cowan, Cranmer, Gross and Vitells,
    "Asymptotic formulae for likelihood-based tests of new physics",
    arXiv:1007.1727, in its standard form with a background uncertainty
    sigma_b; with sigma_b = 0 it reduces to sqrt(2((s+b) ln(1+s/b) - s)).
    """
    s = np.asarray(s, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sb2 = np.asarray(sigma_b, dtype=np.float64) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        z0 = 2.0 * ((s + b) * np.log1p(s / b) - s)
        zs = 2.0 * (
            (s + b) * np.log((s + b) * (b + sb2) / (b * b + (s + b) * sb2))
            - (b * b / sb2) * np.log1p(sb2 * s / (b * (b + sb2)))
        )
        z2 = np.where(sb2 > 0, zs, z0)
        z = np.sqrt(np.clip(z2, 0.0, None))
    return np.where((b > 0) & np.isfinite(z), z, np.nan)


def best_discovery_significance(
    y_true: Any,
    scores: Any,
    n_signal: float = 100.0,
    n_background: float = 1000.0,
    rel_background_uncertainty: float = 0.05,
    min_background_mc: int = 100,
) -> dict[str, float]:
    """Best Asimov significance over thresholds on ``scores``.

    ``n_signal`` and ``n_background`` are expected yields before the cut; a
    threshold keeping fractions eps_s, eps_b gives s = n_signal * eps_s and
    b = n_background * eps_b, with uncertainty rel * b. Thresholds keeping
    fewer than ``min_background_mc`` simulated background events are skipped,
    so the optimum is not a fluctuation of the finite test sample.
    """
    y = _as_bool(y_true)
    fpr, tpr, thr = roc_curve(y, scores)
    n_neg = int((~y).sum())
    bkg_mc = fpr * n_neg
    s = n_signal * tpr
    b = n_background * fpr
    z = asimov_significance(s, b, rel_background_uncertainty * b)
    z = np.where(bkg_mc >= min_background_mc, z, np.nan)
    if not np.isfinite(z).any():
        return {"z": float("nan")}
    i = int(np.nanargmax(z))
    return {
        "z": float(z[i]),
        "threshold": float(thr[i]),
        "signal_efficiency": float(tpr[i]),
        "background_efficiency": float(fpr[i]),
        "s": float(s[i]),
        "b": float(b[i]),
    }


def binary_report(y_true: Any, probs: Any) -> dict[str, float]:
    """The standard set of binary-classification metrics for one split."""
    y = _as_bool(y_true)
    p = np.asarray(probs, dtype=np.float64).ravel()
    out = {
        "n": int(y.size),
        "positive_fraction": float(y.mean()),
        "auc": roc_auc(y, p),
        "accuracy": accuracy(y, p),
        "log_loss": log_loss(y, p),
        "signal_eff_at_bkg_eff_0.01": signal_efficiency_at(y, p, 0.01),
        "signal_eff_at_bkg_eff_0.1": signal_efficiency_at(y, p, 0.1),
        "bkg_rejection_at_signal_eff_0.5": background_rejection_at(y, p, 0.5),
    }
    return {k: (float(v) if isinstance(v, float) and math.isfinite(v) else v) for k, v in out.items()}
