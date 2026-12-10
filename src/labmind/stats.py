"""Statistics for deciding whether a change is real.

Two sources of noise matter and are different:

* **seed noise**, from initialization and data order, measured by training
  several seeds of one config (``seed_summary``, ``welch_test``);
* **test-sample noise**, from the finite evaluation set, measured for AUC by
  DeLong's method (``auc_ci``, ``delong_test``, paired on the same events).

A claim "B beats A" needs B's improvement to exceed seed noise; a claim
"we beat the paper" additionally needs the published uncertainty
(``compare_to_published``). Pure NumPy; no SciPy required.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from labmind.metrics import _as_bool


# ---------------------------------------------------------------- distributions
def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with ``df`` degrees of freedom."""
    if not math.isfinite(df) or df > 1e7:
        return normal_sf(t)
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return tail if t >= 0 else 1.0 - tail


def student_t_ppf(q: float, df: float) -> float:
    """Quantile of Student's t (bisection on the CDF)."""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - student_t_sf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- seed statistics
def seed_summary(values: Sequence[float], conf: float = 0.95) -> dict[str, float]:
    """Mean, sample std, SEM and a t-interval over seeds."""
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"n": 0}
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    out = {"n": n, "mean": mean, "std": std, "min": float(v.min()), "max": float(v.max())}
    if n > 1:
        sem = std / math.sqrt(n)
        half = student_t_ppf(0.5 + conf / 2.0, n - 1) * sem
        out.update(sem=sem, ci_low=mean - half, ci_high=mean + half)
    return out


def welch_test(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> dict[str, float]:
    """Welch's unequal-variance t-test of mean2 - mean1 (two-sided p)."""
    v1 = (s1 * s1) / n1 if n1 > 0 else 0.0
    v2 = (s2 * s2) / n2 if n2 > 0 else 0.0
    se = math.sqrt(v1 + v2)
    diff = m2 - m1
    if se == 0.0:
        return {"diff": diff, "se": 0.0, "t": math.inf if diff else 0.0, "df": math.nan,
                "p": 0.0 if diff else 1.0}
    t = diff / se
    num = (v1 + v2) ** 2
    den = (v1 * v1 / (n1 - 1) if n1 > 1 else 0.0) + (v2 * v2 / (n2 - 1) if n2 > 1 else 0.0)
    df = num / den if den > 0 else math.inf
    p = 2.0 * student_t_sf(abs(t), df)
    return {"diff": diff, "se": se, "t": t, "df": df, "p": min(1.0, p)}


def compare_to_published(values: Sequence[float], published: float, published_std: float | None,
                         published_n: int | None, higher_is_better: bool = True,
                         alpha: float = 0.05) -> dict[str, Any]:
    """Is our mean over seeds better than a published mean +- std over n runs?

    Missing published std or n are treated conservatively: a single seed of
    ours (or a published point without spread) can only be "consistent" or
    "above/below the point value", never "significantly better".
    """
    ours = seed_summary(values)
    out: dict[str, Any] = {"ours": ours, "published": published, "published_std": published_std,
                           "published_n": published_n}
    if ours.get("n", 0) == 0:
        out["verdict"] = "no results"
        return out
    diff = ours["mean"] - published
    out["diff"] = diff
    sign = 1.0 if higher_is_better else -1.0
    if ours["n"] < 2 or not published_std or not published_n or published_n < 2:
        out["test"] = None
        out["verdict"] = (
            "above the published value (no significance test possible: need >=2 seeds and a published spread)"
            if sign * diff > 0 else "not above the published value"
        )
        return out
    test = welch_test(published, published_std, published_n, ours["mean"], ours["std"], ours["n"])
    out["test"] = test
    if test["p"] < alpha:
        out["verdict"] = "significantly better" if sign * diff > 0 else "significantly worse"
    else:
        out["verdict"] = "consistent with published (difference not significant)"
    return out


# ---------------------------------------------------------------- DeLong (AUC)
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = xs.size
    bounds = np.concatenate(([0], np.nonzero(np.diff(xs))[0] + 1, [n]))
    starts, ends = bounds[:-1], bounds[1:]
    avg = (starts + ends - 1) / 2.0 + 1.0
    out = np.empty(n, dtype=np.float64)
    out[order] = np.repeat(avg, ends - starts)
    return out


def _fast_delong(preds: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance for k score vectors on the same events.

    Sun & Xu, "Fast implementation of DeLong's algorithm for comparing the
    areas under correlated receiver operating characteristic curves",
    IEEE Signal Processing Letters 21 (2014) 1389.
    """
    pos = preds[:, y]
    neg = preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    aucs = np.empty(k)
    v01 = np.empty((k, m))
    v10 = np.empty((k, n))
    for r in range(k):
        tx = _midrank(pos[r])
        ty = _midrank(neg[r])
        tz = _midrank(np.concatenate((pos[r], neg[r])))
        aucs[r] = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        v01[r] = (tz[:m] - tx) / n
        v10[r] = 1.0 - (tz[m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def auc_ci(y_true: Any, scores: Any, conf: float = 0.95) -> dict[str, float]:
    """AUC with its DeLong standard error and normal-approximation interval."""
    y = _as_bool(y_true)
    s = np.asarray(scores, dtype=np.float64).ravel()[None, :]
    aucs, cov = _fast_delong(s, y)
    auc = float(aucs[0])
    se = float(math.sqrt(max(cov[0, 0], 0.0)))
    zq = abs(_normal_ppf(0.5 + conf / 2.0))
    return {"auc": auc, "se": se, "ci_low": auc - zq * se, "ci_high": auc + zq * se}


def delong_test(y_true: Any, scores_a: Any, scores_b: Any) -> dict[str, float]:
    """Paired test of AUC(b) - AUC(a) on the same events (two-sided p)."""
    y = _as_bool(y_true)
    preds = np.vstack([np.asarray(scores_a, dtype=np.float64).ravel(),
                       np.asarray(scores_b, dtype=np.float64).ravel()])
    aucs, cov = _fast_delong(preds, y)
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    se = math.sqrt(max(var, 0.0))
    diff = float(aucs[1] - aucs[0])
    z = diff / se if se > 0 else (math.inf if diff else 0.0)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "diff": diff, "se": se, "z": z,
            "p": 2.0 * normal_sf(abs(z)) if math.isfinite(z) else 0.0}


def _normal_ppf(q: float) -> float:
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 1.0 - normal_sf(mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(fn: Callable[..., float], *arrays: Any, n_boot: int = 200, conf: float = 0.95,
                 seed: int = 0) -> dict[str, float]:
    """Percentile bootstrap interval of ``fn(*arrays)`` resampling events jointly."""
    arrays = [np.asarray(a) for a in arrays]
    n = arrays[0].shape[0]
    rng = np.random.default_rng(seed)
    point = float(fn(*arrays))
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = fn(*(a[idx] for a in arrays))
    lo, hi = np.nanpercentile(stats, [50 * (1 - conf), 50 * (1 + conf)])
    return {"value": point, "std": float(np.nanstd(stats, ddof=1)), "ci_low": float(lo), "ci_high": float(hi)}
