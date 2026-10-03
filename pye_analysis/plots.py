"""Stage 5 — figures (brief §8).

Static matplotlib, because the output is a report artifact: PNG for the HTML
report, SVG/PDF for print. Every figure follows one house style:

  * colour encodes *subject identity* and is assigned per gateway in a fixed
    order, never cycled, so a subject keeps its colour across every figure;
  * a legend is always present for two or more series, so identity is never
    carried by colour alone (the HTML report also ships the numbers as a table);
  * grid and spines are recessive, marks are thin, and no figure uses a second
    y-axis — two measures of different scale get two panels.

Palette: validated categorical slots 1-3 (blue / orange / aqua). Three slots
clear the CVD and normal-vision separation floors for all pairs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates          # noqa: E402
import matplotlib.pyplot as plt            # noqa: E402

from .constants import DEFAULT_RESAMPLE    # noqa: E402

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"]
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#dedddb"
SURFACE = "#fcfcfb"

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK_PRIMARY,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 1.6,
    "text.color": INK_PRIMARY,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
}


def use_style() -> None:
    """Apply the house style to the global matplotlib rcParams."""
    plt.rcParams.update(STYLE)


def color_map(gateways: list[str]) -> dict[str, str]:
    """Fixed colour per gateway, assigned in sorted order and never cycled."""
    return {g: SERIES_COLORS[i % len(SERIES_COLORS)] for i, g in enumerate(sorted(gateways))}


def _label(gid: str, subjects: dict | None) -> str:
    if subjects and str(gid) in subjects:
        return subjects[str(gid)].display
    return str(gid)


def _finish(ax, title: str, ylabel: str, n_series: int) -> None:
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylabel(ylabel)
    if n_series >= 2:
        ax.legend(loc="upper left", ncols=min(n_series, 3))
    ax.set_axisbelow(True)


def timeseries(frame: pd.DataFrame, column: str, title: str, ylabel: str,
               subjects: dict | None = None, resample: str | None = DEFAULT_RESAMPLE,
               figsize=(11, 3.4)):
    """Both subjects overlaid on one axis (brief §8.1).

    30-second samples over a 30-day window overplot into a solid band, so the
    series are resampled to `resample` means first; pass `resample=None` to plot
    raw samples. Resampling means gaps stay gaps: a period with no samples is
    NaN and matplotlib leaves the line broken there rather than interpolating.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    colors = color_map(sorted(frame["gateway_id"].dropna().unique().tolist()))
    n = 0
    for gid, group in frame.groupby("gateway_id", sort=True, dropna=True):
        series = group.set_index("timestamp")[column].sort_index()
        if resample:
            series = series.resample(resample).mean()
        if series.dropna().empty:
            continue
        ax.plot(series.index, series.to_numpy(), color=colors[gid],
                label=_label(gid, subjects), solid_capstyle="round")
        n += 1
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    _finish(ax, title, ylabel, n)
    return fig


def daily_bars(frame: pd.DataFrame, column: str, title: str, ylabel: str,
               subjects: dict | None = None, freq: str = "D", figsize=(11, 3.4)):
    """Per-day mean with a +/-1 std error bar, subjects side by side (brief §8.2)."""
    use_style()
    from .kpi import daily

    stats = daily(frame, column, freq=freq)
    fig, ax = plt.subplots(figsize=figsize)
    if stats.empty:
        _finish(ax, title, ylabel, 0)
        return fig

    gateways = sorted(stats["gateway_id"].unique().tolist())
    colors = color_map(gateways)
    periods = sorted(stats["period"].unique())
    x = np.arange(len(periods))
    # A 2px surface gap between adjacent bars: width leaves a slot free.
    width = 0.8 / max(len(gateways), 1) * 0.9

    for i, gid in enumerate(gateways):
        sub = stats[stats["gateway_id"] == gid].set_index("period").reindex(periods)
        offset = (i - (len(gateways) - 1) / 2) * (width / 0.9)
        ax.bar(x + offset, sub["mean"].to_numpy(), width=width,
               color=colors[gid], label=_label(gid, subjects),
               yerr=sub["std"].to_numpy(), error_kw={"elinewidth": 1,
                                                    "ecolor": INK_SECONDARY,
                                                    "capsize": 2, "alpha": 0.7})
    step = max(1, len(periods) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([pd.Timestamp(p).strftime("%m-%d") for p in periods[::step]],
                       rotation=0)
    ax.grid(axis="x", visible=False)
    _finish(ax, f"{title} — {freq} mean ±1 std", ylabel, len(gateways))
    return fig


def distribution(frame: pd.DataFrame, column: str, title: str, xlabel: str,
                 subjects: dict | None = None, figsize=(7.5, 3.6)):
    """One violin per subject over the whole window (brief §8.3).

    The violin carries the shape; the overlaid box carries the quartiles and
    median, so the comparison does not rest on reading two silhouettes.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    gateways = sorted(frame["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)

    data, labels, used = [], [], []
    for gid in gateways:
        values = pd.to_numeric(frame.loc[frame["gateway_id"] == gid, column],
                               errors="coerce").dropna()
        if values.empty:
            continue
        data.append(values.to_numpy())
        labels.append(_label(gid, subjects))
        used.append(gid)
    if not data:
        _finish(ax, title, xlabel, 0)
        return fig

    parts = ax.violinplot(data, vert=False, showextrema=False, widths=0.8)
    for body, gid in zip(parts["bodies"], used):
        body.set_facecolor(colors[gid])
        body.set_alpha(0.35)
        body.set_edgecolor(colors[gid])
        body.set_linewidth(1.2)
    box = ax.boxplot(data, vert=False, widths=0.12, showfliers=False,
                     patch_artist=True,
                     medianprops={"color": SURFACE, "linewidth": 1.4})
    for patch, gid in zip(box["boxes"], used):
        patch.set_facecolor(colors[gid])
        patch.set_edgecolor(colors[gid])
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", pad=10)
    return fig


def scatter_process_vs_system(joined: pd.DataFrame, subjects: dict | None = None,
                              figsize=(6.4, 5.2), max_points: int = 8000):
    """Process CPU against system CPU, one point per sample (brief §8.4).

    Visualises KPI-7 and how much of the system's CPU the workload accounts for.
    A y=x reference line marks the floor: points can only sit above it, and the
    vertical distance is background activity.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    if joined.empty:
        _finish(ax, "Process CPU vs system CPU", "cpu_all_pct (%)", 0)
        return fig

    gateways = sorted(joined["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    for gid in gateways:
        sub = joined[joined["gateway_id"] == gid][["cpu_pct", "cpu_all_pct"]].dropna()
        if len(sub) > max_points:
            sub = sub.sample(max_points, random_state=0)
        ax.scatter(sub["cpu_pct"], sub["cpu_all_pct"], s=9, alpha=0.35,
                   color=colors[gid], edgecolors="none", label=_label(gid, subjects))
    limit = float(np.nanmax([joined["cpu_pct"].max(), joined["cpu_all_pct"].max(), 1]))
    ax.plot([0, limit], [0, limit], color=INK_SECONDARY, linewidth=1,
            linestyle="--", alpha=0.6, label="y = x (no background load)")
    ax.set_xlabel("process cpu_pct (%)")
    _finish(ax, "Process CPU vs system CPU", "system cpu_all_pct (%)", len(gateways) + 1)
    return fig


def cumulative_energy(system: pd.DataFrame, subjects: dict | None = None,
                      figsize=(11, 3.6)):
    """Cumulative modelled energy over the window (brief §8.5).

    `energy_est_cumul_wh` resets on every collector restart, so sessions are
    concatenated end-to-end by integrating `energy_est_delta_wh` instead —
    which is what "reset sessions concatenated" means in practice.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    gateways = sorted(system["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    n = 0
    for gid in gateways:
        sub = system[system["gateway_id"] == gid].sort_values("timestamp")
        series = sub["energy_est_delta_wh"].fillna(0).cumsum()
        if series.empty:
            continue
        ax.plot(sub["timestamp"], series.to_numpy(), color=colors[gid],
                label=_label(gid, subjects))
        # Direct label at the series end — relief for the low-contrast slots.
        ax.annotate(f"{series.iloc[-1]:.1f} Wh",
                    (sub["timestamp"].iloc[-1], series.iloc[-1]),
                    textcoords="offset points", xytext=(4, 0), va="center",
                    fontsize=8, color=colors[gid])
        n += 1
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    _finish(ax, "Cumulative modelled energy (sessions concatenated)", "Wh", n)
    return fig


def kpi_bars(comparison: pd.DataFrame, figsize=(8.5, 5.0)):
    """Ratio bar per KPI: how many times subject A's value is subject B's.

    Plotted on a log axis around 1.0 so "twice as much" and "half as much" are
    the same visual distance from parity. KPIs with no ratio (a single subject,
    or a NaN value) are omitted.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    if "ratio" not in comparison:
        ax.set_axis_off()
        return fig
    sub = comparison.dropna(subset=["ratio"])
    sub = sub[np.isfinite(sub["ratio"]) & (sub["ratio"] > 0)]
    if sub.empty:
        ax.set_axis_off()
        return fig
    y = np.arange(len(sub))
    # One colour for every bar: here the bar's meaning is a magnitude, not an
    # identity, and reusing the subject hues for "above/below parity" would make
    # colour encode rank.
    ax.barh(y, sub["ratio"], color=SERIES_COLORS[0], height=0.62)
    ax.axvline(1.0, color=INK_SECONDARY, linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{k.upper()} {n}" for k, n in zip(sub["kpi"], sub["name"])])
    flags = sub["flag"] if "flag" in sub else [""] * len(sub)
    for i, (r, flag) in enumerate(zip(sub["ratio"], flags)):
        text = f"{r:.2f}x" + (f"  {flag}" if flag else "")
        # Below-parity bars get their label past the parity line, not on top of it.
        ax.annotate(text, (max(r, 1.0), i), textcoords="offset points", xytext=(6, 0),
                    fontsize=8, ha="left", va="center", color=INK_SECONDARY)
    # Leave room for the longest direct label past the widest bar.
    left, right = ax.get_xlim()
    ax.set_xlim(left, right * 3)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    cols = comparison.attrs.get("subject_columns", ["A", "B"])
    ax.set_title(f"KPI ratio — {cols[0]} / {cols[1]} (log scale, 1.0 = parity)",
                 loc="left", pad=10)
    return fig


def save(fig, outdir: Path | str, name: str,
         formats: tuple[str, ...] = ("png", "svg")) -> list[Path]:
    """Write one figure in each requested format and close it."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = outdir / f"{name}.{fmt}"
        fig.savefig(path, format=fmt)
        paths.append(path)
    plt.close(fig)
    return paths
