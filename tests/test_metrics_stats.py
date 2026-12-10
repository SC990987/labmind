import math

import numpy as np
import pytest

from labmind import metrics, stats


@pytest.fixture
def scored():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 3000)
    a = y * 0.8 + rng.normal(size=y.size)
    b = y * 0.9 + rng.normal(size=y.size) + 0.3 * a
    return y, a, b


def test_auc_matches_sklearn_with_ties(scored):
    sk = pytest.importorskip("sklearn.metrics")
    y, a, _ = scored
    assert metrics.roc_auc(y, a) == pytest.approx(sk.roc_auc_score(y, a), abs=1e-12)
    coarse = np.round(a, 1)  # many ties
    assert metrics.roc_auc(y, coarse) == pytest.approx(sk.roc_auc_score(y, coarse), abs=1e-12)


def test_roc_curve_and_working_points(scored):
    y, a, _ = scored
    fpr, tpr, thr = metrics.roc_curve(y, a)
    assert fpr[0] <= fpr[-1] and tpr[-1] == pytest.approx(1.0) and fpr[-1] == pytest.approx(1.0)
    assert np.all(np.diff(thr) <= 0)
    assert np.trapezoid(tpr, fpr) == pytest.approx(metrics.roc_auc(y, a), abs=1e-9)
    eff = metrics.signal_efficiency_at(y, a, 0.1)
    assert 0.0 < eff < 1.0


def _slow_delong(y, preds):
    """Textbook DeLong structural components (O(m*n))."""
    pos = [p[y == 1] for p in preds]
    neg = [p[y == 0] for p in preds]
    m, n = len(pos[0]), len(neg[0])
    v10, v01, aucs = [], [], []
    for x, z in zip(pos, neg):
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        v10.append(psi.mean(axis=1))
        v01.append(psi.mean(axis=0))
        aucs.append(psi.mean())
    s10 = np.cov(np.vstack(v10))
    s01 = np.cov(np.vstack(v01))
    return np.array(aucs), s10 / m + s01 / n


def test_delong_matches_textbook(scored):
    y, a, b = scored
    y, a, b = y[:600], np.round(a[:600], 2), b[:600]
    aucs, cov = _slow_delong(y, [a, b])
    res = stats.delong_test(y, a, b)
    assert res["auc_a"] == pytest.approx(aucs[0], abs=1e-12)
    assert res["auc_b"] == pytest.approx(aucs[1], abs=1e-12)
    se = math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    assert res["se"] == pytest.approx(se, rel=1e-9)
    assert res["p"] == pytest.approx(2 * stats.normal_sf(abs(res["diff"] / se)), rel=1e-9)
    ci = stats.auc_ci(y, a)
    assert ci["se"] == pytest.approx(math.sqrt(cov[0, 0]), rel=1e-9)
    assert ci["ci_low"] < ci["auc"] < ci["ci_high"]


def test_distributions_match_scipy():
    sp = pytest.importorskip("scipy.stats")
    special = pytest.importorskip("scipy.special")
    for z in (0.0, 0.5, 1.96, 4.0):
        assert stats.normal_sf(z) == pytest.approx(sp.norm.sf(z), rel=1e-9)
    for a, b, x in ((0.5, 3.0, 0.2), (2.0, 5.0, 0.7), (10.0, 0.5, 0.99)):
        assert stats.betainc(a, b, x) == pytest.approx(special.betainc(a, b, x), rel=1e-8)
    for t, df in ((0.3, 3), (2.1, 7.5), (5.0, 30)):
        assert stats.student_t_sf(t, df) == pytest.approx(sp.t.sf(t, df), rel=1e-7)
    assert stats.student_t_ppf(0.975, 4) == pytest.approx(sp.t.ppf(0.975, 4), rel=1e-6)


def test_welch_matches_scipy():
    sp = pytest.importorskip("scipy.stats")
    x = np.array([0.885, 0.887, 0.884, 0.886])
    y = np.array([0.888, 0.891, 0.889])
    ref = sp.ttest_ind(y, x, equal_var=False)
    res = stats.welch_test(x.mean(), x.std(ddof=1), len(x), y.mean(), y.std(ddof=1), len(y))
    assert res["t"] == pytest.approx(ref.statistic, rel=1e-9)
    assert res["p"] == pytest.approx(ref.pvalue, rel=1e-6)


def test_compare_to_published_verdicts():
    better = stats.compare_to_published([0.890, 0.891, 0.889], 0.885, 0.001, 5)
    assert better["verdict"] == "significantly better"
    single = stats.compare_to_published([0.890], 0.885, 0.001, 5)
    assert single["test"] is None and single["verdict"].startswith("above the published value")
    no_spread = stats.compare_to_published([0.890, 0.891], 0.885, None, None)
    assert "no significance test" in no_spread["verdict"]
    same = stats.compare_to_published([0.885, 0.886, 0.884], 0.885, 0.002, 5)
    assert same["verdict"].startswith("consistent")
    lower_better = stats.compare_to_published([0.10, 0.11, 0.10], 0.20, 0.01, 5, higher_is_better=False)
    assert lower_better["verdict"] == "significantly better"


def test_asimov_significance():
    s, b = 10.0, 100.0
    z0 = math.sqrt(2 * ((s + b) * math.log(1 + s / b) - s))
    assert float(metrics.asimov_significance(s, b)) == pytest.approx(z0, rel=1e-12)
    # tiny background uncertainty recovers the no-uncertainty formula; uncertainty lowers Z
    assert float(metrics.asimov_significance(s, b, 1e-4)) == pytest.approx(z0, rel=1e-5)
    assert float(metrics.asimov_significance(s, b, 10.0)) < z0
    # large-b limit: Z -> s / sqrt(b + sigma_b^2)
    s, b, sb = 50.0, 1e6, 300.0
    assert float(metrics.asimov_significance(s, b, sb)) == pytest.approx(s / math.sqrt(b + sb * sb), rel=1e-3)
    assert math.isnan(float(metrics.asimov_significance(5.0, 0.0)))


def test_best_discovery_significance(scored):
    y, a, _ = scored
    res = metrics.best_discovery_significance(y, a, n_signal=100, n_background=1000, min_background_mc=100)
    assert res["z"] > 0
    assert res["background_efficiency"] * (y == 0).sum() >= 100 - 1e-9
    worse = metrics.best_discovery_significance(y, a + np.random.default_rng(1).normal(size=y.size) * 3)
    assert worse["z"] < res["z"]


def test_seed_summary_ci():
    s = stats.seed_summary([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["std"] == pytest.approx(1.0) and s["ci_low"] < 2.0 < s["ci_high"]
    assert stats.seed_summary([])["n"] == 0
