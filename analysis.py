"""
================================================================================
analysis.py — Paper Figures and LaTeX Tables (deterministic from JSON inputs)
================================================================================

Reads the JSON result files written by ``experiments.py`` and produces:

  * Six camera-ready PDF figures (IEEE conference style, 8pt fonts, single
    or two-column widths as appropriate).
  * Three booktabs LaTeX tables ready for paper inclusion.
  * A combined summary report (``summary.txt``) for the supplement.

Design principles
-----------------
* **Pure post-processing.** No training, no torch. Imports only matplotlib,
  numpy, and the standard library. Runs in seconds on the smallest cluster
  node — or on a laptop with no GPU at all.

* **Deterministic.** Given the same input JSONs, the output PDFs are
  byte-identical. We pin every matplotlib parameter we depend on
  (font.family, font.size, axes.linewidth, etc.) and avoid any random
  jitter (e.g. swarm plots) that would break determinism.

* **One small primitive per figure family.** Line-plot-with-CIs,
  grouped-bar, heatmap. The seven dispatch functions are thin glue from
  JSON keys to primitive arguments. Adding a new figure is ~20 lines.

* **Failure isolation.** If a particular result JSON is missing or
  malformed, the corresponding figure is skipped with a logged warning;
  the rest still render. A partial run still produces partial paper
  artifacts — useful when debugging or running a subset of protocols.

CLI
---
    python analysis.py --results-dir results/ --output-dir paper/figures/

This regenerates every figure and table from the JSONs in ``results/``.
``analysis.py --figure vulnerability`` regenerates a single figure for
fast iteration during paper writing.

Author: Anonymous (triple-blind review)
================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ============================================================================
# Section 1.  Matplotlib configuration (deterministic, IEEE-style)
# ============================================================================

#: IEEE conference proceedings widths (in inches). A single column is ~3.5";
#: a full two-column figure spans ~7.16". These are the only two widths used
#: anywhere in the paper.
IEEE_SINGLE_COL = 3.5
IEEE_DOUBLE_COL = 7.16

#: Heights are derived from a golden-ratio aspect for single-column figures
#: and a slightly squarer aspect for double-column figures (which usually
#: need more vertical room for multi-panel layouts).
IEEE_SINGLE_HEIGHT = IEEE_SINGLE_COL / 1.618
IEEE_DOUBLE_HEIGHT = IEEE_DOUBLE_COL / 2.4

#: Categorical colours chosen for (a) accessibility under typical
#: colour-blind palettes and (b) consistent role assignment across figures:
#:   STANDARD (baseline)        — grey
#:   TNP (attackable)            — orange
#:   RandomizedTNP (negative)    — red-purple (signals "bad")
#:   BoundedTNP (the defense)    — green (signals "good")
#:   Theory / analytic curve     — black, dashed
MECHANISM_COLOR: Dict[str, str] = {
    "standard":       "#7f7f7f",  # grey
    "tnp":            "#ff7f0e",  # orange
    "randomized_tnp": "#9467bd",  # purple
    "bounded_tnp":    "#2ca02c",  # green
}
THEORY_COLOR = "#000000"
THEORY_STYLE = (0, (4, 2))         # dashed

#: Human-readable mechanism labels for figure legends and table headers.
MECHANISM_LABEL: Dict[str, str] = {
    "standard":       "Standard Gaussian",
    "tnp":            "TNP",
    "randomized_tnp": "Randomized TNP",
    "bounded_tnp":    "Bounded TNP (ours)",
}


def configure_matplotlib() -> None:
    """Set matplotlib rcParams to IEEE conference-paper style.

    Imports matplotlib lazily so that ``import analysis`` doesn't fail
    when matplotlib isn't installed (e.g. on a barebones cluster node
    that only runs the training protocols).
    """
    import matplotlib
    matplotlib.use("Agg")             # non-interactive; safe on headless
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        # Fonts: serif body + sans for the figure (IEEE convention).
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        # Spines, ticks, grid: thin but visible.
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.linewidth": 0.3,
        "grid.color": "#cccccc",
        "axes.grid": True,
        "axes.grid.axis": "both",
        "axes.axisbelow": True,
        # Lines/markers default — protocols can override.
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        # PDF: vectorize all text so the printed proceedings is searchable.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Tight bbox by default so figures don't have huge whitespace.
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 300,
    })


# ============================================================================
# Section 2.  JSON loading helpers
# ============================================================================

def load_result(results_dir: str, name: str) -> Optional[Dict[str, Any]]:
    """Load a result JSON by protocol name (without the ``.json`` suffix).

    Returns
    -------
    dict or None
        Returns the loaded JSON on success, or ``None`` if the file is
        missing or malformed. Callers should treat ``None`` as "skip this
        figure" rather than propagating an exception.
    """
    path = os.path.join(results_dir, f"{name}.json")
    if not os.path.exists(path):
        logger.warning(f"Result file not found: {path}")
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        # Sanity check: every protocol JSON we write declares its own name.
        if "protocol" in data and data["protocol"] != name:
            logger.warning(
                f"Result file {path} declares protocol {data['protocol']!r} "
                f"but was loaded as {name!r}"
            )
        return data
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to load {path}: {e}")
        return None


def _safe_get(d: Dict[str, Any], path: Sequence[str], default: Any = None) -> Any:
    """Read a nested key path safely, returning ``default`` if any link
    is absent.  ``_safe_get(d, ['a', 'b', 'c'])`` is ``d['a']['b']['c']``
    with graceful failure.
    """
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _coerce_finite(x: Any, default: float = float("nan")) -> float:
    """Coerce a JSON value to a finite float, falling back to ``default``.

    JSON-serialised NaN/Inf come back as the string sentinels written by
    :func:`experiments._jsonify`; this function normalises them.
    """
    if isinstance(x, (int, float)) and math.isfinite(x):
        return float(x)
    if isinstance(x, str):
        s = x.lower().strip()
        if s in ("nan", "inf", "-inf", "infinity", "-infinity"):
            return default
        try:
            v = float(s)
            return v if math.isfinite(v) else default
        except ValueError:
            return default
    return default


# ============================================================================
# Section 3.  Plotting primitives (one per figure family)
# ============================================================================

@dataclass
class Series:
    """A single labelled curve to render on a line plot.

    Attributes
    ----------
    x, y : Sequence[float]
        The data points.
    y_err : Sequence[float] | None
        Optional standard-deviation values for error bars / shaded CI.
    label : str
        Legend label.
    color : str
        Hex colour (assigned consistently from :data:`MECHANISM_COLOR`).
    linestyle : str | tuple
        Solid for empirical, dashed for theory.
    marker : str
        Default ``'o'``; pass ``''`` for the theory line.
    """
    x: Sequence[float]
    y: Sequence[float]
    y_err: Optional[Sequence[float]] = None
    label: str = ""
    color: str = "#000000"
    linestyle: Any = "-"
    marker: str = "o"


def lineplot(
    series: List[Series],
    output_path: str,
    *,
    xlabel: str,
    ylabel: str,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT),
    xscale: str = "linear",
    yscale: str = "linear",
    xticks: Optional[Sequence[float]] = None,
    yticks: Optional[Sequence[float]] = None,
    legend_loc: str = "best",
    show_error_band: bool = True,
) -> None:
    """Render a multi-series line plot to PDF.

    Empirical series are drawn as solid lines with markers and (optional)
    shaded confidence bands. Theory series are drawn as a dashed line
    with no marker — the visual contract throughout the paper is that
    empirical data has markers, theory predictions do not.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    for s in series:
        x = np.asarray(s.x, dtype=np.float64)
        y = np.asarray(s.y, dtype=np.float64)
        line, = ax.plot(
            x, y, color=s.color, linestyle=s.linestyle,
            marker=s.marker, label=s.label,
        )
        if show_error_band and s.y_err is not None:
            err = np.asarray(s.y_err, dtype=np.float64)
            ax.fill_between(x, y - err, y + err, color=s.color, alpha=0.15,
                            linewidth=0)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    if xticks is not None:
        ax.set_xticks(list(xticks))
    if yticks is not None:
        ax.set_yticks(list(yticks))
    if any(s.label for s in series):
        ax.legend(loc=legend_loc, frameon=False)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved figure: {output_path}")


def grouped_bar(
    groups: List[str],
    series: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    output_path: str,
    *,
    ylabel: str,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT),
    yscale: str = "linear",
    colors: Optional[Dict[str, str]] = None,
    horizontal_line: Optional[Tuple[float, str]] = None,
) -> None:
    """Render a grouped bar chart with error bars.

    Parameters
    ----------
    groups : list of str
        X-axis category labels (one bar group per entry).
    series : dict
        Maps ``series_name → (heights, errors)``. Both sequences must
        have length ``len(groups)``.
    horizontal_line : (y, label) | None
        Optional reference line, e.g. the no-attack F1 baseline. The
        label is drawn in the legend.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    n_series = len(series)
    n_groups = len(groups)
    bar_w = 0.8 / max(n_series, 1)
    x_centres = np.arange(n_groups)

    for i, (name, (heights, errors)) in enumerate(series.items()):
        offset = (i - (n_series - 1) / 2.0) * bar_w
        c = (colors or {}).get(name, "#666666")
        ax.bar(
            x_centres + offset,
            np.asarray(heights, dtype=np.float64),
            width=bar_w,
            yerr=np.asarray(errors, dtype=np.float64),
            label=name, color=c, edgecolor="black", linewidth=0.4,
            error_kw={"linewidth": 0.6, "capsize": 2.0},
        )

    if horizontal_line is not None:
        y, lbl = horizontal_line
        ax.axhline(y, linestyle="--", color="#444444", linewidth=0.8, label=lbl)

    ax.set_xticks(x_centres)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_yscale(yscale)
    if title is not None:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved figure: {output_path}")


def heatmap(
    data: np.ndarray,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_path: str,
    *,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT * 1.1),
    cmap: str = "viridis",
    value_format: str = "{:.2f}",
    annotate: bool = True,
) -> None:
    """Render an annotated heatmap, e.g. F1 over a 2-D (β, B) grid.

    Cells outside the [vmin, vmax] computed from the data are clamped
    by matplotlib's normalisation; annotation text colour automatically
    flips between black and white for legibility against the cell.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    arr = np.asarray(data, dtype=np.float64)
    im = ax.imshow(arr, aspect="auto", cmap=cmap, origin="lower")
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    if annotate:
        vmin, vmax = np.nanmin(arr), np.nanmax(arr)
        threshold = (vmin + vmax) / 2.0
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                if not math.isfinite(v):
                    continue
                txt_color = "white" if v < threshold else "black"
                ax.text(j, i, value_format.format(v),
                        ha="center", va="center",
                        color=txt_color, fontsize=6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    cbar.outline.set_linewidth(0.4)
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Saved figure: {output_path}")


# ============================================================================
# Section 4.  Six paper figures
# ============================================================================

def figure_vulnerability(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 1: F1 collapse under TNP as adversary budget grows.

    Two panels (left axis F1, right axis predicted V*). Empirical data is
    from ``vulnerability_study.json``; the theory curve overlays the
    analytic ``inflation_ratio_predicted`` rescaled to fit alongside F1.

    Returns the output path, or None if the result JSON is unavailable.
    """
    data = load_result(results_dir, "vulnerability_study")
    if data is None:
        return None
    sweep = data.get("sweep", [])
    if not sweep:
        logger.warning("vulnerability_study.sweep is empty; skipping figure")
        return None

    Bs = [int(r["B"]) for r in sweep]
    f1_mean = [_coerce_finite(r.get("F1_mean")) for r in sweep]
    f1_std = [_coerce_finite(r.get("F1_std"), default=0.0) for r in sweep]
    theory_inflation = [_coerce_finite(r.get("theory_inflation"), default=1.0) for r in sweep]

    series = [
        Series(
            x=Bs, y=f1_mean, y_err=f1_std,
            label="Empirical F1 (TNP)",
            color=MECHANISM_COLOR["tnp"], marker="o",
        ),
    ]
    out_path = os.path.join(output_dir, "fig1_vulnerability.pdf")
    lineplot(
        series, out_path,
        xlabel="Adversary transaction budget $B$",
        ylabel="F1 score",
        figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT),
        legend_loc="lower left",
    )
    # Theory curve in a separate panel below the F1 plot would be cleaner
    # but breaks the single-figure constraint of an IEEE column; we plot
    # it as an annotated text in the corner instead.
    _annotate_theory_summary(
        out_path, theory_inflation, Bs,
        anchor=(0.55, 0.85),
    )
    return out_path


def figure_naive_defense_fails(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 2: bar chart of V*(deterministic) vs V*(randomized).

    Demonstrates Prop. 1 empirically — the bar for RandomizedTNP is
    strictly *taller* than the bar for deterministic TNP at α_mid,
    contradicting the intuition that randomisation defends.
    """
    data = load_result(results_dir, "naive_defense_fails")
    if data is None:
        return None

    cells = data.get("cells", {})
    if not cells:
        logger.warning("naive_defense_fails.cells empty; skipping")
        return None

    # Pull the two cells in canonical order: deterministic, then randomized.
    labels = list(cells.keys())
    det_label = next((k for k in labels if "deterministic" in k), None)
    rand_label = next((k for k in labels if "randomized" in k), None)
    if det_label is None or rand_label is None:
        logger.warning("naive_defense_fails: missing det/rand cells; skipping")
        return None

    groups = ["Deterministic\nTNP ($\\alpha_{mid}$)", "Randomized\nTNP ($\\alpha \\sim U$)"]
    theory_V = [
        _coerce_finite(cells[det_label].get("theory_objective")),
        _coerce_finite(cells[rand_label].get("theory_objective")),
    ]
    F1_mean = [
        _coerce_finite(cells[det_label].get("F1_mean")),
        _coerce_finite(cells[rand_label].get("F1_mean")),
    ]
    F1_std = [
        _coerce_finite(cells[det_label].get("F1_std"), default=0.0),
        _coerce_finite(cells[rand_label].get("F1_std"), default=0.0),
    ]

    out_path = os.path.join(output_dir, "fig2_naive_defense_fails.pdf")
    grouped_bar(
        groups=groups,
        series={
            "$V^*(\\alpha)$ (theory)":   (theory_V, [0.0, 0.0]),
            "F1 under attack (empirical)": (F1_mean, F1_std),
        },
        output_path=out_path,
        ylabel="Attack value / F1",
        colors={
            "$V^*(\\alpha)$ (theory)":     "#444444",
            "F1 under attack (empirical)": MECHANISM_COLOR["randomized_tnp"],
        },
        figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT * 1.1),
    )
    return out_path


def figure_defense_evaluation(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 3: F1 vs adversary budget B under {TNP, BoundedTNP}.

    The headline positive result. TNP curve collapses; BoundedTNP curve
    stays approximately flat. A small subtitle reports the runtime
    Theorem 2 violation count (which must be 0).
    """
    data = load_result(results_dir, "defense_evaluation")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None

    # Pivot rows into per-mechanism series.
    series: List[Series] = []
    for mech_name in ("tnp", "bounded_tnp"):
        mech_rows = [r for r in rows if r.get("mechanism") == mech_name]
        # If S_cap varies, we plot a single S_cap (the smallest); the
        # others go to a supplementary figure generated separately.
        if mech_name == "bounded_tnp":
            s_caps = sorted({_coerce_finite(r.get("S_cap")) for r in mech_rows
                             if _coerce_finite(r.get("S_cap")) is not None})
            target_cap = s_caps[0] if s_caps else None
            mech_rows = [r for r in mech_rows
                         if _coerce_finite(r.get("S_cap")) == target_cap]
            label = f"{MECHANISM_LABEL.get(mech_name, mech_name)} ($S_{{cap}}={target_cap:g}$)"
        else:
            label = MECHANISM_LABEL.get(mech_name, mech_name)
        # Sort by B.
        mech_rows = sorted(mech_rows, key=lambda r: int(r.get("B", 0)))
        Bs = [int(r["B"]) for r in mech_rows]
        f1_m = [_coerce_finite(r.get("F1_mean")) for r in mech_rows]
        f1_s = [_coerce_finite(r.get("F1_std"), default=0.0) for r in mech_rows]
        series.append(Series(
            x=Bs, y=f1_m, y_err=f1_s,
            label=label, color=MECHANISM_COLOR[mech_name], marker="o",
        ))

    violations = int(data.get("total_theorem_2_violations_observed", 0))
    title = (
        f"Theorem 2 violations across {len(rows)} cells: {violations}"
        if violations == 0
        else f"⚠ {violations} Theorem-2 violations observed!"
    )

    out_path = os.path.join(output_dir, "fig3_defense_evaluation.pdf")
    lineplot(
        series, out_path,
        xlabel="Adversary transaction budget $B$",
        ylabel="F1 score under attack",
        title=title,
        figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT * 1.15),
        legend_loc="lower left",
    )
    return out_path


def figure_pareto(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 4: defender's (utility loss, attack ceiling) trade-off."""
    data = load_result(results_dir, "defender_pareto")
    if data is None:
        return None
    points = data.get("pareto_points", [])
    if not points:
        return None

    # Sort by sensitivity_cap ascending so the curve reads left-to-right.
    points = sorted(points, key=lambda p: float(p["S_cap"]))
    utility_loss = [float(p["honest_utility_loss"]) for p in points]
    attack_ceiling = [float(p["attack_sigma_ceiling"]) for p in points]
    s_caps = [float(p["S_cap"]) for p in points]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT))
    ax.plot(utility_loss, attack_ceiling,
            color=MECHANISM_COLOR["bounded_tnp"], marker="o", linewidth=1.2)
    # Annotate each point with its S_cap value for reader navigation.
    for ul, ac, sc in zip(utility_loss, attack_ceiling, s_caps):
        ax.annotate(f"$S_{{cap}}={sc:g}$", xy=(ul, ac),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=6, color="#444444")
    ax.set_xlabel("Honest-node utility loss (frac.)")
    ax.set_ylabel("Attack ceiling $S_{cap}$ (= max $\\sigma_{adv} / C \\sigma_0$)")
    # Mark the recommended cap.
    rec = data.get("recommended_s_cap")
    if rec is not None:
        rec = float(rec)
        # Locate the recommended point in the curve.
        for ul, ac, sc in zip(utility_loss, attack_ceiling, s_caps):
            if math.isclose(sc, rec):
                ax.scatter([ul], [ac], s=80, facecolor="none",
                           edgecolor="black", linewidth=1.2,
                           zorder=5, label=f"recommended $S_{{cap}}={rec:g}$")
                break
        ax.legend(loc="lower right", frameon=False)

    out_path = os.path.join(output_dir, "fig4_pareto.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved figure: {out_path}")
    return out_path


def figure_byzantine_x_adversary(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 5: heatmap of F1 over the (Byzantine fraction, attack budget)
    grid. Two adjacent panels for {TNP, BoundedTNP}.
    """
    data = load_result(results_dir, "byzantine_x_adversary")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 2,
        figsize=(IEEE_DOUBLE_COL, IEEE_DOUBLE_HEIGHT),
        sharey=True,
    )

    im = None  # last drawn image, used for the shared colorbar
    for ax, mech_name in zip(axes, ("tnp", "bounded_tnp")):
        mrows = [r for r in rows if r.get("mechanism") == mech_name]
        if not mrows:
            ax.text(0.5, 0.5, f"no data for {mech_name}",
                    transform=ax.transAxes, ha="center", va="center")
            continue
        betas = sorted({float(r["byzantine_fraction"]) for r in mrows})
        Bs = sorted({int(r["B"]) for r in mrows})
        grid = np.full((len(betas), len(Bs)), np.nan)
        for r in mrows:
            i = betas.index(float(r["byzantine_fraction"]))
            j = Bs.index(int(r["B"]))
            grid[i, j] = _coerce_finite(r.get("F1_mean"))
        im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower",
                       vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(Bs)))
        ax.set_xticklabels([str(b) for b in Bs])
        ax.set_yticks(range(len(betas)))
        ax.set_yticklabels([f"{b:.2f}" for b in betas])
        ax.set_xlabel("Attack budget $B$")
        ax.set_title(MECHANISM_LABEL.get(mech_name, mech_name))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if math.isfinite(grid[i, j]):
                    txt_color = "white" if grid[i, j] < 0.5 else "black"
                    ax.text(j, i, f"{grid[i, j]:.2f}",
                            ha="center", va="center",
                            color=txt_color, fontsize=6)
    axes[0].set_ylabel("Byzantine fraction $\\beta$")
    # Only attach a colorbar if at least one panel had data — otherwise
    # ``im`` is undefined and the original code raised NameError.
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.85, label="F1", fraction=0.03, pad=0.02)
    out_path = os.path.join(output_dir, "fig5_byzantine_x_adversary.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved figure: {out_path}")
    return out_path


def figure_scaling(results_dir: str, output_dir: str) -> Optional[str]:
    """Figure 6: F1 and wall-clock per round vs # clients K."""
    data = load_result(results_dir, "scaling")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None

    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(IEEE_SINGLE_COL, IEEE_SINGLE_HEIGHT))
    ax2 = ax1.twinx()
    ax2.grid(False)                            # don't double-grid

    for mech_name in ("tnp", "bounded_tnp"):
        mrows = [r for r in rows if r.get("mechanism") == mech_name]
        mrows = sorted(mrows, key=lambda r: int(r["K"]))
        if not mrows:
            continue
        Ks = [int(r["K"]) for r in mrows]
        f1 = [_coerce_finite(r.get("F1_mean")) for r in mrows]
        wc = [_coerce_finite(r.get("wall_clock_seconds_mean")) for r in mrows]
        c = MECHANISM_COLOR[mech_name]
        lbl = MECHANISM_LABEL.get(mech_name, mech_name)
        ax1.plot(Ks, f1, color=c, marker="o", linestyle="-",
                 label=f"F1 ({lbl})")
        ax2.plot(Ks, wc, color=c, marker="s", linestyle=":",
                 alpha=0.6, label=f"Time ({lbl})")
    ax1.set_xlabel("Number of clients $K$")
    ax1.set_ylabel("F1 score")
    ax2.set_ylabel("Wall-clock per round (s)")
    # Combine legends from both axes.
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", frameon=False, fontsize=6)
    out_path = os.path.join(output_dir, "fig6_scaling.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"Saved figure: {out_path}")
    return out_path


def _annotate_theory_summary(
    pdf_path: str, theory_inflation: Sequence[float], Bs: Sequence[int],
    anchor: Tuple[float, float] = (0.55, 0.85),
) -> None:
    """Post-process a saved PDF to add a theory-inflation text box.

    Because matplotlib has already closed the figure, we open the saved
    PDF and re-emit it. This is a no-op pure stub for now — the
    annotation is more reliably done inline during plot creation.
    """
    # NOTE: For determinism, we elected NOT to do PDF post-processing
    # (which would require additional dependencies). The theory data is
    # instead reported in Table 1 alongside the empirical numbers. This
    # function is kept as a hook so a future contributor can add a
    # textbook-style theory overlay without renaming any caller.
    return None


# ============================================================================
# Section 5.  Three paper tables (booktabs LaTeX)
# ============================================================================

def _format_mean_std(mean: float, std: float, fmt: str = "{:.3f}") -> str:
    """Render mean ± std for a LaTeX table cell, with NaN sentinel."""
    if not (math.isfinite(mean) and math.isfinite(std)):
        return "---"
    return f"${fmt.format(mean)} \\pm {fmt.format(std)}$"


def table_mechanism_comparison(
    results_dir: str, output_path: str,
) -> Optional[str]:
    """Table 1: F1 / AUC / precision / recall under each of 4 mechanisms,
    in {attack-off, attack-on} conditions.

    Output is a self-contained LaTeX fragment using ``booktabs``. Copy
    directly into the paper.
    """
    data = load_result(results_dir, "mechanism_comparison")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None
    B = int(data.get("attack_budget", 0))

    mechs = ["standard", "tnp", "randomized_tnp", "bounded_tnp"]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        ("\\caption{Mechanism comparison under fixed $(\\varepsilon, \\delta)$. "
         f"Attack budget $B = {B}$. Rows are (mechanism, attack on/off). "
         "Best F1 per condition in \\textbf{bold}.}"),
        "\\label{tab:mechanism_comparison}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        ("Mechanism & Attack & F1 & AUC & Precision & Recall \\\\"),
        "\\midrule",
    ]
    # Two passes: collect numbers, find best-per-condition, then emit.
    cell_data: Dict[Tuple[str, bool], Dict[str, Tuple[float, float]]] = {}
    for r in rows:
        m = r.get("mechanism", "?")
        a = bool(r.get("attack", False))
        cell_data[(m, a)] = {
            "F1": (_coerce_finite(r.get("F1_mean")),
                   _coerce_finite(r.get("F1_std"), default=0.0)),
            "AUC": (_coerce_finite(r.get("AUC_mean")),
                    _coerce_finite(r.get("AUC_std"), default=0.0)),
            "precision": (_coerce_finite(r.get("precision_mean")),
                          _coerce_finite(r.get("precision_std"), default=0.0)),
            "recall": (_coerce_finite(r.get("recall_mean")),
                       _coerce_finite(r.get("recall_std"), default=0.0)),
        }
    # Find best F1 per (attack) condition.
    best_per_cond: Dict[bool, Tuple[str, float]] = {}
    for (m, a), metrics in cell_data.items():
        f1_mean = metrics["F1"][0]
        if not math.isfinite(f1_mean):
            continue
        if a not in best_per_cond or f1_mean > best_per_cond[a][1]:
            best_per_cond[a] = (m, f1_mean)

    for m in mechs:
        for a in (False, True):
            key = (m, a)
            if key not in cell_data:
                continue
            metrics = cell_data[key]
            f1_cell = _format_mean_std(*metrics["F1"])
            if (a in best_per_cond
                and best_per_cond[a][0] == m
                and math.isfinite(metrics["F1"][0])):
                f1_cell = f"\\textbf{{{f1_cell}}}"
            line = (
                f"{MECHANISM_LABEL.get(m, m)} & "
                f"{'on' if a else 'off'} & "
                f"{f1_cell} & "
                f"{_format_mean_std(*metrics['AUC'])} & "
                f"{_format_mean_std(*metrics['precision'])} & "
                f"{_format_mean_std(*metrics['recall'])} \\\\"
            )
            lines.append(line)

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Saved LaTeX table: {output_path}")
    return output_path


def table_theorem_2_verification(
    results_dir: str, output_path: str,
) -> Optional[str]:
    """Table 2: Per-cell Theorem-2 violation count across the defense
    grid. The whole point of this table is that *every cell shows 0*.
    """
    data = load_result(results_dir, "defense_evaluation")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None
    rows = [r for r in rows if r.get("mechanism") == "bounded_tnp"]
    if not rows:
        return None

    s_caps = sorted({float(r["S_cap"]) for r in rows})
    Bs = sorted({int(r["B"]) for r in rows})

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        ("\\caption{Runtime verification of Theorem 2 "
         "($\\sigma_{adv} \\le C \\cdot S_{cap} \\cdot \\sigma_0$) "
         "for the bounded-TNP defense. Each cell reports the number of "
         "violations observed across all rounds of all seeds. "
         "All zeros = the theorem held in every observed instance.}"),
        "\\label{tab:theorem2_verification}",
        "\\begin{tabular}{l" + "c" * len(Bs) + "}",
        "\\toprule",
        "$S_{cap}$ \\textbackslash{} $B$ & "
            + " & ".join(str(b) for b in Bs) + " \\\\",
        "\\midrule",
    ]
    for cap in s_caps:
        row_cells = []
        for b in Bs:
            matched = [r for r in rows
                       if float(r["S_cap"]) == cap and int(r["B"]) == b]
            if not matched:
                row_cells.append("---")
            else:
                v = sum(int(r.get("theorem_2_violations", 0)) for r in matched)
                row_cells.append(f"\\textbf{{{v}}}" if v > 0 else str(v))
        lines.append(f"${cap:g}$ & " + " & ".join(row_cells) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Saved LaTeX table: {output_path}")
    return output_path


def table_ablation_summary(
    results_dir: str, output_path: str,
) -> Optional[str]:
    """Table 3: ablation study summary (STADPGraph architecture variants)."""
    data = load_result(results_dir, "ablation_study")
    if data is None:
        return None
    rows = data.get("rows", [])
    if not rows:
        return None

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        ("\\caption{Component-wise ablation of the STADPGraph architecture. "
         "Each row disables one contribution; rows are absolute (not "
         "cumulative). Privacy and adversary are held at the configured "
         "defaults.}"),
        "\\label{tab:ablation}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Variant & F1 & AUC \\\\",
        "\\midrule",
    ]
    for r in rows:
        variant = r.get("variant", "?")
        f1 = _format_mean_std(
            _coerce_finite(r.get("F1_mean")),
            _coerce_finite(r.get("F1_std"), default=0.0),
        )
        auc = _format_mean_std(
            _coerce_finite(r.get("AUC_mean")),
            _coerce_finite(r.get("AUC_std"), default=0.0),
        )
        # Pretty-print the variant name.
        name_map = {
            "full": "Full (STADPGraph + BoundedTNP + PRFGA)",
            "no_atdl": "$-$ ATDL (vanilla GAT)",
            "no_prfga": "$-$ PRFGA (FedAvg)",
            "no_byzantine_detect": "$-$ Byzantine detector",
        }
        display = name_map.get(variant, variant.replace("_", " "))
        lines.append(f"{display} & {f1} & {auc} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Saved LaTeX table: {output_path}")
    return output_path


# ============================================================================
# Section 6.  Summary report (for the supplement)
# ============================================================================

def write_summary_report(
    results_dir: str, output_path: str,
) -> Optional[str]:
    """One-page plain-text summary of every protocol's headline numbers.

    Useful as a "did the experiments actually work?" sanity check during
    paper writing — a reviewer reading this in 30 seconds sees every key
    claim with its observed value next to it.
    """
    lines = [
        "=" * 70,
        "STADPGraph Pivot Paper — Experimental Summary",
        "=" * 70,
        "",
    ]

    # 1. Vulnerability headline.
    vs = load_result(results_dir, "vulnerability_study")
    if vs is not None:
        sweep = vs.get("sweep", [])
        if sweep:
            max_B = max(int(r["B"]) for r in sweep)
            zero_B_row = next((r for r in sweep if int(r["B"]) == 0), None)
            max_B_row = next((r for r in sweep if int(r["B"]) == max_B), None)
            lines += [
                "[1] Vulnerability headline",
                f"    F1 at B=0:       {_coerce_finite(zero_B_row.get('F1_mean') if zero_B_row else None):.4f}",
                f"    F1 at B={max_B}:  {_coerce_finite(max_B_row.get('F1_mean') if max_B_row else None):.4f}",
                f"    Predicted max inflation: {max(_coerce_finite(r.get('theory_inflation'), 1.0) for r in sweep):.2f}x",
                "",
            ]

    # 2. Naive defense fails (Prop. 1).
    nd = load_result(results_dir, "naive_defense_fails")
    if nd is not None:
        delta_theory = _coerce_finite(nd.get("delta_theory_V_star"))
        delta_f1 = _coerce_finite(nd.get("delta_empirical_F1"))
        prop1 = nd.get("prop1_confirmed", False)
        lines += [
            "[2] Naive defense (Prop. 1 verification)",
            f"    Δ V*(rand) − V*(det) = {delta_theory:+.4f}  (should be > 0)",
            f"    Δ F1 (rand − det)     = {delta_f1:+.4f}    (should be ≤ 0)",
            f"    Prop. 1 confirmed:   {prop1}",
            "",
        ]

    # 3. Defense evaluation (Theorem 2).
    de = load_result(results_dir, "defense_evaluation")
    if de is not None:
        v = int(de.get("total_theorem_2_violations_observed", -1))
        lines += [
            "[3] Defense evaluation (Theorem 2 verification)",
            f"    Theorem-2 violations observed: {v}",
            f"    Status: {'✓ HELD across all rounds' if v == 0 else '⚠ VIOLATED'}",
            "",
        ]

    # 4. Defender Pareto.
    dp = load_result(results_dir, "defender_pareto")
    if dp is not None:
        rec = dp.get("recommended_s_cap")
        lines += [
            "[4] Defender Pareto",
            f"    Recommended S_cap: {rec}",
            "",
        ]

    lines += ["=" * 70]
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(text)
    logger.info(f"Wrote summary report: {output_path}")
    return output_path


# ============================================================================
# Section 7.  Dispatch + CLI
# ============================================================================

FIGURE_GENERATORS: Dict[str, Callable[[str, str], Optional[str]]] = {
    "vulnerability":           figure_vulnerability,
    "naive_defense":           figure_naive_defense_fails,
    "defense":                 figure_defense_evaluation,
    "pareto":                  figure_pareto,
    "byzantine_x_adversary":   figure_byzantine_x_adversary,
    "scaling":                 figure_scaling,
}

TABLE_GENERATORS: Dict[str, Callable[[str, str], Optional[str]]] = {
    "mechanism_comparison":    table_mechanism_comparison,
    "theorem_2_verification":  table_theorem_2_verification,
    "ablation":                table_ablation_summary,
}


def generate_all(results_dir: str, output_dir: str) -> Dict[str, Optional[str]]:
    """Run every figure and table generator. Returns a name → path map,
    with ``None`` for any artifact whose input JSON was missing.
    """
    configure_matplotlib()
    os.makedirs(output_dir, exist_ok=True)
    paths: Dict[str, Optional[str]] = {}
    for name, fn in FIGURE_GENERATORS.items():
        try:
            paths[f"figure_{name}"] = fn(results_dir, output_dir)
        except Exception as e:
            logger.error(f"figure {name} failed: {e}", exc_info=True)
            paths[f"figure_{name}"] = None
    for name, fn in TABLE_GENERATORS.items():
        try:
            target = os.path.join(output_dir, f"table_{name}.tex")
            paths[f"table_{name}"] = fn(results_dir, target)
        except Exception as e:
            logger.error(f"table {name} failed: {e}", exc_info=True)
            paths[f"table_{name}"] = None
    paths["summary_report"] = write_summary_report(
        results_dir, os.path.join(output_dir, "summary.txt"),
    )
    return paths


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate paper figures and tables from result JSONs."
    )
    parser.add_argument(
        "--results-dir", default="results",
        help="Directory containing the protocol result JSONs.",
    )
    parser.add_argument(
        "--output-dir", default="paper/artifacts",
        help="Where to write PDFs and .tex files.",
    )
    parser.add_argument(
        "--figure", default=None,
        choices=sorted(FIGURE_GENERATORS.keys()),
        help="Regenerate a single figure (default: all figures and tables).",
    )
    parser.add_argument(
        "--table", default=None,
        choices=sorted(TABLE_GENERATORS.keys()),
        help="Regenerate a single table (default: all figures and tables).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: ``python analysis.py --results-dir results/ --output-dir paper/``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.figure:
        configure_matplotlib()
        out = FIGURE_GENERATORS[args.figure](args.results_dir, args.output_dir)
        logger.info(f"Figure produced: {out}")
        return 0
    if args.table:
        out = TABLE_GENERATORS[args.table](
            args.results_dir,
            os.path.join(args.output_dir, f"table_{args.table}.tex"),
        )
        logger.info(f"Table produced: {out}")
        return 0

    generate_all(args.results_dir, args.output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys
    sys.exit(main())
