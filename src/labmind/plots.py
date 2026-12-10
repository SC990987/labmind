"""Figures for study reports: learning curves over seeds and comparisons of configurations.

Each figure is saved twice: PNG for Markdown and PDF (vector, fonts embedded)
for LaTeX. matplotlib is an optional dependency (``pip install
"labmind[plots]"``). Nothing else in labmind imports it, and nothing here
touches pyplot's global state, so this module is safe to call from a
notebook.

The style rules below make every figure read the same way:

- light surface, a recessive hairline grid and axes, text in two inks;
- 1.5 pt lines, with seed spread shown as a band at 10 % opacity;
- one hue per configuration, in a fixed order. Color follows the
  configuration, never its rank. At most eight configurations per chart,
  and the baseline is always grey;
- comparisons of named configurations use a single hue (the axis names
  them);
- two measures never share an axis: each gets its own panel.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BASELINE_COLOR = "#666666"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
MAX_SERIES = len(PALETTE)
DPI = 200

RC = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "legend.frameon": False,
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


class PlotError(RuntimeError):
    pass


def available() -> bool:
    from importlib.util import find_spec

    return find_spec("matplotlib") is not None


def _matplotlib():
    try:
        import matplotlib
    except ImportError as exc:
        raise PlotError('figures need matplotlib: pip install "labmind[plots]"') from exc
    return matplotlib


@contextmanager
def style() -> Iterator[Any]:
    """Yield ``matplotlib.figure.Figure`` with the report style active (restored afterwards). For an analysis
    figure in the same style::

        with plots.style() as Figure:
            fig = Figure(figsize=(6.4, 3.6), layout="constrained")
            ax = fig.subplots()
            ax.plot(x, y, color=plots.PALETTE[0], lw=1.5)
            plots.save(fig, "reports/<id>/figures/error-by-border-distance")
    """
    mpl = _matplotlib()
    from matplotlib.figure import Figure

    with mpl.rc_context(RC):
        yield Figure


def save(fig: Any, base: str | Path) -> dict[str, str]:
    """Write ``<base>.png`` (for Markdown) and ``<base>.pdf`` (vector, for LaTeX); returns both paths."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    png = base.parent / f"{base.name}.png"
    pdf = base.parent / f"{base.name}.pdf"
    fig.savefig(png, dpi=DPI)
    fig.savefig(pdf, metadata={"Creator": "labmind", "CreationDate": None})
    return {"png": str(png), "pdf": str(pdf)}


def direction(mode: str) -> str:
    return "lower is better" if str(mode).lower() == "min" else "higher is better"


# ---------------------------------------------------------------- learning curves
def aggregate(runs: Sequence[Sequence[tuple[float, float]]]) -> dict[str, np.ndarray]:
    """Mean, sample std and count over runs at each x. Runs may have different lengths."""
    xs = sorted({float(x) for run in runs for x, y in run
                 if x is not None and y is not None and math.isfinite(float(y))})
    pos = {x: j for j, x in enumerate(xs)}
    grid = np.full((len(runs), len(xs)), np.nan)
    for i, run in enumerate(runs):
        for x, y in run:
            if x is not None and y is not None and math.isfinite(float(y)):
                grid[i, pos[float(x)]] = float(y)  # a repeated x keeps its last value
    n = np.isfinite(grid).sum(axis=0)
    mean = np.zeros(len(xs))
    std = np.zeros(len(xs))
    for j in range(len(xs)):
        col = grid[np.isfinite(grid[:, j]), j]
        mean[j] = col.mean()
        std[j] = col.std(ddof=1) if col.size > 1 else 0.0
    return {"x": np.asarray(xs), "mean": mean, "std": std, "n": n}


def plot_curves(series: list[dict[str, Any]], base: str | Path, *, ylabel: str, xlabel: str = "epoch",
                mode: str = "max", title: str | None = None) -> dict[str, Any]:
    """One line per configuration: the mean over seeds, with a ±1 std band where two or more seeds exist.

    ``series`` is ``[{"label": str, "runs": [[(x, y), ...], ...], "baseline": bool}]`` in a stable order.
    The baseline is grey; the others take the palette in order, so each configuration keeps its hue
    while the set is unchanged. Epochs that not every seed reached (early stopping, a run still going)
    are drawn lighter. Returns the PNG and PDF paths, a caption and the labels left out (beyond eight).
    """
    base = Path(base)

    def has_data(s: dict) -> bool:
        return any(len(r) for r in s.get("runs") or [])

    baseline = [(BASELINE_COLOR, s) for s in series if s.get("baseline")][:1]
    others = [s for s in series if not s.get("baseline")]
    omitted = [s["label"] for s in others[MAX_SERIES:] if has_data(s)]
    # Hues go by position in the input, so a configuration keeps its hue when another has no data yet.
    drawn = [(c, s) for c, s in baseline + list(zip(PALETTE, others[:MAX_SERIES])) if has_data(s)]
    if not drawn:
        raise PlotError(f"no data to plot for {base.name}")
    partial = False
    with style() as Figure:
        fig = Figure(figsize=(6.4, 3.6), layout="constrained")
        ax = fig.subplots()
        ax.grid(axis="x", visible=False)
        for color, s in drawn:
            is_base = bool(s.get("baseline"))
            agg = aggregate(s["runs"])
            x, mean, std, n = agg["x"], agg["mean"], agg["std"], agg["n"]
            n_max = int(n.max())
            full = n == n_max
            label = f"{s['label']} (n={n_max})" + (" · baseline" if is_base else "")
            if (n >= 2).any():
                ax.fill_between(x, mean - std, mean + std, where=n >= 2, color=color, alpha=0.10, lw=0,
                                zorder=2)
            solid = np.where(full, mean, np.nan)
            ax.plot(x, solid, color=color, lw=1.5, label=label, zorder=3)
            if not full.all():
                partial = True
                edge = ~full | np.roll(~full, 1) | np.roll(~full, -1)
                ax.plot(x, np.where(edge, mean, np.nan), color=color, lw=1.2, alpha=0.45, zorder=3)
            if len(x) == 1:
                ax.plot(x, mean, "o", color=color, ms=6, mec=SURFACE, mew=1.5, zorder=4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"{ylabel} ({direction(mode)})")
        ax.margins(x=0.01)
        ax.ticklabel_format(axis="y", useOffset=False)
        if title:
            ax.set_title(title)
        if len(drawn) >= 2:
            ax.legend(loc="best")
        files = save(fig, base)
    caption = "Mean over seeds (line) and ±1 standard deviation (band, where two or more seeds exist)"
    if partial:
        caption += "; lighter segments are epochs that not every seed reached"
    if omitted:
        caption += f"; {len(omitted)} more configuration(s) left out to keep the chart readable: {', '.join(omitted)}"
    return {**files, "caption": caption + ".", "omitted": omitted}


# ---------------------------------------------------------------- comparisons
def plot_comparison(groups: list[dict[str, Any]], panels: list[dict[str, Any]], base: str | Path, *,
                    title: str | None = None) -> dict[str, Any]:
    """Named configurations side by side, one panel per measure.

    Each seed is a small dot. The mean is a large dot with a ±1 std whisker. The baseline is grey, with a
    dashed hairline at its mean. ``groups`` is ``[{"label": str, "baseline": bool}]`` top to bottom.
    ``panels`` is ``[{"label": str, "mode": "max"|"min", "values": [[seed values], ...]}]``, with one
    values list per group (empty when not measured).
    """
    base = Path(base)
    n_groups = len(groups)
    if not n_groups or not panels:
        raise PlotError(f"no data to plot for {base.name}")
    with style() as Figure:
        from matplotlib.ticker import MaxNLocator

        height = max(1.9, 0.75 + 0.36 * n_groups)
        width = 6.4 if len(panels) == 1 else 7.2
        fig = Figure(figsize=(width, height), layout="constrained")
        axes = fig.subplots(1, len(panels), sharey=True, squeeze=False)[0]
        ys = np.arange(n_groups)[::-1].astype(float)
        for ax, panel in zip(axes, panels):
            ax.grid(axis="y", visible=False)
            base_mean = None
            for g, y, vals in zip(groups, ys, panel["values"]):
                v = np.asarray([float(x) for x in vals if x is not None and math.isfinite(float(x))])
                if v.size == 0:
                    ax.text(0.01, y, "not measured", transform=ax.get_yaxis_transform(), va="center",
                            ha="left", fontsize=7.5, color=INK_2)
                    continue
                color = BASELINE_COLOR if g.get("baseline") else PALETTE[0]
                jitter = np.linspace(-0.13, 0.13, v.size) if v.size > 1 else np.zeros(1)
                ax.scatter(v, y + jitter, s=12, color=color, alpha=0.45, lw=0, zorder=2)
                mean = float(v.mean())
                std = float(v.std(ddof=1)) if v.size > 1 else None
                ax.errorbar(mean, y, xerr=std, fmt="o", color=color, ms=7, mec=SURFACE, mew=1.5,
                            elinewidth=1.5, capsize=0, zorder=3)
                if g.get("baseline"):
                    base_mean = mean
            if base_mean is not None:
                ax.axvline(base_mean, color=BASELINE_COLOR, lw=0.8, ls=(0, (3, 3)), alpha=0.8, zorder=1)
            ax.set_xlabel(f"{panel['label']} ({direction(panel.get('mode', 'max'))})")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.ticklabel_format(axis="x", useOffset=False)
            ax.set_ylim(-0.6, n_groups - 0.4)
        counts = []
        for i in range(n_groups):
            ns = [len([x for x in p["values"][i] if x is not None]) for p in panels]
            counts.append(max(ns) if ns else 0)
        axes[0].set_yticks(ys)
        axes[0].set_yticklabels([f"{g['label']} (n={c})" for g, c in zip(groups, counts)])
        axes[0].tick_params(axis="y", length=0)
        for ax in axes[1:]:
            ax.tick_params(axis="y", length=0)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
        files = save(fig, base)
    caption = ("Each small dot is one seed; the large dot and whisker show the mean ± 1 standard deviation over "
               "seeds; the dashed line marks the baseline mean (grey).")
    return {**files, "caption": caption}
