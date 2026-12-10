"""Report figures: aggregation over seeds, and the curve and comparison charts (when matplotlib is installed)."""

import math

import numpy as np
import pytest

from labmind import plots


def test_aggregate_over_seeds_of_different_lengths():
    agg = plots.aggregate([[(1, 0.5), (2, 0.6), (3, float("nan"))], [(1, 0.7), (2, 0.8)], [(1, 0.6)]])
    assert agg["x"].tolist() == [1.0, 2.0]
    assert agg["mean"].tolist() == pytest.approx([0.6, 0.7])
    assert agg["std"][0] == pytest.approx(0.1) and agg["std"][1] == pytest.approx(math.sqrt(0.02))
    assert agg["n"].tolist() == [3, 2]
    single = plots.aggregate([[(1, 0.5)]])
    assert single["std"].tolist() == [0.0] and single["n"].tolist() == [1]
    assert plots.direction("min") == "lower is better" and plots.direction("max") == "higher is better"


def test_curves_and_comparison_are_saved_as_png_and_pdf(tmp_path):
    pytest.importorskip("matplotlib")
    rng = np.random.default_rng(0)
    series = [{"label": "control", "baseline": True,
               "runs": [[(e, 0.8 + 0.01 * e + rng.normal(0, 0.002)) for e in range(1, 6)] for _ in range(3)]}]
    series += [{"label": f"fix {i}", "runs": [[(e, 0.81 + 0.01 * e) for e in range(1, 4 + (s % 2))] for s in range(2)]}
               for i in range(10)]
    res = plots.plot_curves(series, tmp_path / "curves", ylabel="val_auc (higher is better)")
    assert (tmp_path / "curves.png").stat().st_size > 1000 and (tmp_path / "curves.pdf").is_file()
    assert res["caption"].startswith("Mean over seeds (line)")
    assert res["omitted"] == ["fix 8", "fix 9"]  # eight hues, then the rest is left out and named
    assert "left out to keep the chart readable" in res["caption"]

    groups = [{"label": "control (n=3)", "baseline": True}, {"label": "fix (n=3)"}, {"label": "other (n=0)"}]
    panels = [{"label": "val_auc", "mode": "max", "values": [[0.85, 0.851, 0.849], [0.86, 0.861, 0.858], []]},
              {"label": "val_edge_auc", "mode": "max", "values": [[0.78, 0.779, 0.781], [0.82, 0.821, 0.818], []]}]
    res = plots.plot_comparison(groups, panels, tmp_path / "comparison", title="Screening")
    assert (tmp_path / "comparison.png").is_file() and (tmp_path / "comparison.pdf").is_file()
    assert "dashed" in res["caption"]
    with pytest.raises(plots.PlotError):
        plots.plot_comparison([], panels, tmp_path / "empty")


def test_style_and_save_for_figures_of_ones_own(tmp_path):
    pytest.importorskip("matplotlib")
    with plots.style() as Figure:
        fig = Figure(figsize=(4, 3), layout="constrained")
        ax = fig.subplots()
        ax.plot([0, 1, 2], [0.7, 0.8, 0.82], color=plots.PALETTE[0], lw=1.5, label="fix")
        out = plots.save(fig, tmp_path / "mine")
    assert (tmp_path / "mine.png").is_file() and (tmp_path / "mine.pdf").is_file()
    assert set(out) >= {"png", "pdf"}
