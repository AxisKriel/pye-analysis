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

from .constants import (DEFAULT_RESAMPLE, EXPECTED_GPI, EXPECTED_VSZ_RSS,  # noqa: E402
                        NUM_CPUS,
                        P_MODEL_IDLE_MW, P_MODEL_SCALE_MW)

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
    # The legend sits in its own row between the title and the axes: inside the
    # axes it collides with whichever series runs along the top.
    ax.set_title(title, loc="left", pad=26 if n_series >= 2 else 10)
    ax.set_ylabel(ylabel)
    if n_series >= 2:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=min(n_series, 3),
                  borderaxespad=0.2)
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


def timeseries_multiples(frame: pd.DataFrame, column: str, title: str, ylabel: str,
                         subjects: dict | None = None,
                         resample: str | None = DEFAULT_RESAMPLE, row_height=2.0,
                         width=11):
    """One time-series panel per subject on a shared time axis, own y-scale each.

    For metrics whose subjects differ by orders of magnitude: on one axis the
    smaller series is flattened into the baseline. A log axis is no remedy when
    a series is mostly zero, since log cannot draw zero. Independent y-scales
    are only honest when stated, so each panel's title gives that subject's
    mean and its share of zero samples, and the figure title says the scales
    differ.
    """
    use_style()
    gateways = sorted(frame["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    fig, axes = plt.subplots(max(len(gateways), 1), 1, sharex=True, squeeze=False,
                             figsize=(width, 0.9 + row_height * max(len(gateways), 1)),
                             gridspec_kw={"hspace": 0.45})
    for ax, gid in zip(axes[:, 0], gateways):
        raw = frame[frame["gateway_id"] == gid].set_index("timestamp")[column].sort_index()
        values = raw.dropna()
        series = raw.resample(resample).mean() if resample else raw
        ax.plot(series.index, series.to_numpy(), color=colors[gid], solid_capstyle="round")
        ax.set_ylim(bottom=0)
        zero = float((values == 0).mean()) if len(values) else float("nan")
        ax.set_title(f"{_label(gid, subjects)} — mean {values.mean():.3g} {ylabel}, "
                     f"zero in {zero:.1%} of samples", loc="left", fontsize=10, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
    axes[-1, 0].xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    scope = f"{resample} means" if resample else "raw samples"
    fig.suptitle(f"{title} — {scope}, each panel on its own scale", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK_PRIMARY)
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


def _bytes_label(value: float) -> str:
    for unit, scale in (("MB", 1e6), ("kB", 1e3)):
        if value >= scale:
            return f"{value / scale:.3g} {unit}"
    return f"{value:.3g} B"


def size_distribution(frame: pd.DataFrame, column: str, title: str,
                      subjects: dict | None = None, outlier_factor: float = 10.0,
                      figsize=(9, 3.8)):
    """Distribution of non-zero byte sizes per subject, on a log axis (KPI-14).

    Write sizes span orders of magnitude (kB-sized steady writes, MB-sized
    bursts), so a linear axis hides one or the other. Each subject gets a violin
    and quartile box over log10(bytes), the median and 95th percentile as direct
    labels, and every value above `outlier_factor` × its 95th percentile drawn as
    a point. Those points are the samples that dominate a CoV.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    gateways = sorted(frame["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    data, labels, used, stats = [], [], [], []
    for gid in gateways:
        values = pd.to_numeric(frame.loc[frame["gateway_id"] == gid, column],
                               errors="coerce").dropna()
        values = values[values > 0]
        if values.empty:
            continue
        data.append(np.log10(values.to_numpy(float)))
        labels.append(_label(gid, subjects))
        used.append(gid)
        stats.append((values.median(), values.quantile(0.95), values))
    if not data:
        _finish(ax, title, "bytes", 0)
        return fig

    parts = ax.violinplot(data, vert=False, showextrema=False, widths=0.8)
    for body, gid in zip(parts["bodies"], used):
        body.set_facecolor(colors[gid])
        body.set_alpha(0.35)
        body.set_edgecolor(colors[gid])
        body.set_linewidth(1.2)
    box = ax.boxplot(data, vert=False, widths=0.12, showfliers=False, patch_artist=True,
                     whis=(5, 95), medianprops={"color": SURFACE, "linewidth": 1.4})
    for patch, gid in zip(box["boxes"], used):
        patch.set_facecolor(colors[gid])
        patch.set_edgecolor(colors[gid])

    for row, (gid, (median, p95, values)) in enumerate(zip(used, stats), start=1):
        far = values[values > outlier_factor * p95]
        if len(far):
            ax.scatter(np.log10(far.to_numpy(float)), np.full(len(far), row), s=48,
                       color=colors[gid], edgecolors=SURFACE, linewidths=1.5, zorder=3)
            for v in far:
                ax.annotate(_bytes_label(v), (np.log10(v), row), xytext=(0, 8),
                            textcoords="offset points", ha="center", fontsize=8,
                            color=INK_SECONDARY)
        note = f"median {_bytes_label(median)} · p95 {_bytes_label(p95)}"
        if len(far):
            note += f" · {len(far)} above {outlier_factor:g}× p95"
        ax.annotate(note, (0, row - 0.42), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK_SECONDARY)

    lo = np.floor(min(d.min() for d in data))
    hi = np.ceil(max(d.max() for d in data))
    ticks = np.arange(lo, hi + 1)
    ax.set_xticks(ticks, [_bytes_label(10 ** t) for t in ticks])
    ax.set_xlim(lo - 0.1, hi + 0.1)
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"{column} per non-zero sample (log scale); box 25–75%, whiskers 5–95%")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", pad=10)
    return fig


def scatter_process_vs_system(joined: pd.DataFrame, subjects: dict | None = None,
                              figsize=(6.4, 5.2), max_points: int = 8000):
    """Process CPU against system CPU, one point per sample (brief §8.4).

    Visualises KPI-7 and how much of the system's CPU the workload accounts for.
    The process cpu_pct is a percentage of one core and cpu_all_pct of all
    cores, so the floor is y = x / NUM_CPUS: points can only sit above it, and
    the vertical distance is background activity.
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
    limit = float(np.nanmax([joined["cpu_pct"].max(), 1]))
    ax.plot([0, limit], [0, limit / NUM_CPUS], color=INK_SECONDARY, linewidth=1,
            linestyle="--", alpha=0.6, label=f"y = x / {NUM_CPUS} (no background load)")
    ax.set_xlabel("process cpu_pct (% of one core)")
    _finish(ax, "Process CPU vs system CPU", f"system cpu_all_pct (% of {NUM_CPUS} cores)",
            len(gateways) + 1)
    return fig


# Segment hues for the firmware/background split. They encode a component, not
# a subject, so they come from the end of the palette, away from the slots
# color_map hands out first; the pair passes the palette validator.
FIRMWARE_COLOR = SERIES_COLORS[4]
BACKGROUND_COLOR = SERIES_COLORS[2]


def cpu_decomposition(joined: pd.DataFrame, subjects: dict | None = None,
                      figsize=(7.5, 3.8)):
    """Mean system CPU per subject, split into firmware share and background.

    The firmware share is cpu_pct / NUM_CPUS and the background is the rest of
    cpu_all_pct (see `kpi.add_supplementary`). Because the power model is linear
    in cpu_all_pct, the split also apportions any modelled power (KPI-5)
    difference: the caption states how much of the gap between the first two
    subjects the firmware accounts for.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    needed = {"firmware_sys_pct", "background_pct", "cpu_power_est_mw"}
    if joined.empty or not needed <= set(joined.columns):
        ax.set_axis_off()
        return fig

    means = joined.groupby("gateway_id")[sorted(needed)].mean().dropna()
    gateways = sorted(means.index.tolist())
    if not gateways:
        ax.set_axis_off()
        return fig
    x = np.arange(len(gateways))
    fw = means.loc[gateways, "firmware_sys_pct"].to_numpy()
    bg = means.loc[gateways, "background_pct"].to_numpy()
    # A 2px surface gap between the stacked segments.
    kw = {"width": 0.5, "edgecolor": SURFACE, "linewidth": 2}
    ax.bar(x, fw, color=FIRMWARE_COLOR, label=f"Firmware (cpu_pct / {NUM_CPUS})", **kw)
    ax.bar(x, bg, bottom=fw, color=BACKGROUND_COLOR, label="Background (remainder)", **kw)
    for i, gid in enumerate(gateways):
        # Direct labels: relief for segment hues below 3:1 against the surface.
        ax.annotate(f"firmware {fw[i]:.2f}", (x[i] + 0.27, fw[i] / 2), va="center",
                    fontsize=8, color=INK_SECONDARY)
        ax.annotate(f"background {bg[i]:.2f}", (x[i] + 0.27, fw[i] + bg[i] / 2),
                    va="center", fontsize=8, color=INK_SECONDARY)
        ax.annotate(f"system {fw[i] + bg[i]:.2f}%  ·  "
                    f"{means.loc[gid, 'cpu_power_est_mw']:.1f} mW",
                    (x[i], fw[i] + bg[i]), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK_PRIMARY, fontweight="bold")
    ax.set_xticks(x, [_label(g, subjects) for g in gateways])
    ax.set_xlim(-0.5, len(gateways) - 0.1)
    ax.set_ylim(0, float((fw + bg).max()) * 1.2 or 1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"% of {NUM_CPUS} cores")
    # Legend above the axes: inside, it collides with the tallest bar's label.
    ax.set_title("Mean system CPU, split into firmware and background", loc="left", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)
    ax.set_axisbelow(True)

    note = (f"Power model P = {P_MODEL_IDLE_MW} + {P_MODEL_SCALE_MW / 100:g} × cpu_all_pct mW, "
            f"so each CPU point costs {P_MODEL_SCALE_MW / 100:g} mW.")
    if len(gateways) >= 2:
        a, b = gateways[0], gateways[1]
        gap_mw = means.loc[a, "cpu_power_est_mw"] - means.loc[b, "cpu_power_est_mw"]
        fw_mw = (means.loc[a, "firmware_sys_pct"] - means.loc[b, "firmware_sys_pct"]) \
            / 100 * P_MODEL_SCALE_MW
        if gap_mw:
            note = (f"Modelled power gap {abs(gap_mw):.1f} mW; the firmware accounts for "
                    f"{abs(fw_mw):.1f} mW ({100 * fw_mw / gap_mw:.1f}%), background for the "
                    f"rest. " + note)
    ax.text(0, -0.2, note, transform=ax.transAxes, fontsize=8, color=INK_SECONDARY)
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
    # Bars grow from parity (1.0) toward each ratio: on a log axis there is no
    # zero, so a bar anchored at the axis edge has a meaningless length.
    ratios = sub["ratio"].to_numpy(float)
    ax.barh(y, np.abs(ratios - 1.0), left=np.minimum(ratios, 1.0),
            color=SERIES_COLORS[0], height=0.62)
    ax.axvline(1.0, color=INK_SECONDARY, linewidth=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{k.upper()} {n}" for k, n in zip(sub["kpi"], sub["name"])])
    # Ratios only, no OK/unexpected flag: the flag is a bare direction check
    # that cannot express parity (KPI-4) or range (KPI-8) expectations, and a
    # verdict needs the qualifications that live in the analysis text. The
    # flag stays in the KPI comparison table.
    for i, r in enumerate(sub["ratio"]):
        # Two decimals collapse ratios far below parity to "0.00x".
        text = f"{r:.2f}x" if r >= 0.01 else f"{r:.2g}x"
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


def daily_cov(frame: pd.DataFrame, column: str, title: str,
              subjects: dict | None = None, nonzero: bool = False,
              freq: str = "D", figsize=(11, 3.4)):
    """Per-period coefficient of variation (std / mean), subjects side by side.

    The evidence behind a CoV KPI's "lower on N of M days" claim (KPI-6, KPI-14):
    daily_bars shows absolute std, which a lower mean shrinks by itself, so it
    cannot show relative variability. `nonzero` restricts to values > 0, as
    KPI-14 does for write bursts. Periods with fewer than two values, or a zero
    mean, have no CoV and are left empty rather than drawn as 0.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    sub = frame[["gateway_id", "timestamp", column]].dropna() if column in frame else frame
    if nonzero and not sub.empty:
        sub = sub[sub[column] > 0]
    if sub.empty:
        _finish(ax, title, "CoV (std / mean)", 0)
        return fig

    unit = {"D": "day", "h": "hour", "W": "week"}.get(freq, "period")
    stats = (sub.assign(period=sub["timestamp"].dt.floor(freq))
                .groupby(["gateway_id", "period"])[column]
                .agg(mean="mean", std="std", n="count").reset_index())
    stats["cov"] = (stats["std"] / stats["mean"]).where(
        (stats["n"] >= 2) & (stats["mean"] != 0))
    gateways = sorted(stats["gateway_id"].unique().tolist())
    colors = color_map(gateways)
    periods = sorted(stats["period"].unique())
    x = np.arange(len(periods))
    width = 0.8 / max(len(gateways), 1) * 0.9   # leaves the 2px gap between bars

    for i, gid in enumerate(gateways):
        values = stats[stats["gateway_id"] == gid].set_index("period")["cov"].reindex(periods)
        offset = (i - (len(gateways) - 1) / 2) * (width / 0.9)
        ax.bar(x + offset, values.to_numpy(), width=width, color=colors[gid],
               label=_label(gid, subjects))

    # With two subjects, say how many periods the first-sorted one was lower:
    # the count a "lower on N of M days" sentence cites.
    note = ""
    if len(gateways) == 2:
        wide = stats.pivot(index="period", columns="gateway_id", values="cov").dropna()
        if len(wide):
            a, b = gateways
            lower = int((wide[a] < wide[b]).sum())
            note = f" — {_label(a, subjects)} lower on {lower} of {len(wide)} {unit}s"
    step = max(1, len(periods) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([pd.Timestamp(p).strftime("%m-%d") for p in periods[::step]],
                       rotation=0)
    ax.grid(axis="x", visible=False)
    per = {"day": "daily", "hour": "hourly", "week": "weekly"}.get(unit, f"per-{freq}")
    _finish(ax, f"{title} — {per} CoV{note}", "CoV (std / mean)", len(gateways))
    return fig


def burst_context(process: pd.DataFrame, subjects: dict | None = None,
                  column: str = "io_write_delta_bytes", window: str = "6h",
                  figsize=(11, 5.2)):
    """Process CPU and write bytes around each subject's largest write burst.

    One column per subject, CPU on top and writes below on a shared time axis —
    two panels rather than two y-scales on one. The burst is marked in both
    panels, so a reader can check whether a CPU excursion coincides with it.
    Writes use a log scale: a burst is typically orders of magnitude above the
    steady-state write size.
    """
    use_style()
    if process.empty or column not in process or process[column].dropna().empty:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_axis_off()
        return fig
    gateways = sorted(process["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    half = pd.Timedelta(window) / 2
    fig, axes = plt.subplots(2, len(gateways), figsize=figsize, sharex="col",
                             squeeze=False, gridspec_kw={"hspace": 0.12})
    for i, gid in enumerate(gateways):
        sub = process[process["gateway_id"] == gid].sort_values("timestamp")
        cpu_ax, io_ax = axes[0, i], axes[1, i]
        if sub[column].dropna().empty:
            cpu_ax.set_axis_off(); io_ax.set_axis_off()
            continue
        peak = sub.loc[sub[column].idxmax()]
        t0 = peak["timestamp"]
        near = sub[(sub["timestamp"] >= t0 - half) & (sub["timestamp"] <= t0 + half)]
        cpu_ax.plot(near["timestamp"], near["cpu_pct"], color=colors[gid])
        writes = near[column].where(near[column] > 0)
        io_ax.plot(near["timestamp"], writes, color=colors[gid])
        io_ax.set_yscale("log")
        for ax in (cpu_ax, io_ax):
            ax.axvline(t0, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
        io_ax.annotate(f"{peak[column] / 1e6:.1f} MB at {t0:%m-%d %H:%M}", (t0, peak[column]),
                       xytext=(6, -2), textcoords="offset points", va="top",
                       fontsize=8, color=INK_SECONDARY)
        cpu_ax.set_title(_label(gid, subjects), loc="left", fontsize=10, pad=6)
        io_ax.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
        if i == 0:
            cpu_ax.set_ylabel("cpu_pct (%)")
            io_ax.set_ylabel(f"{column} (B, log)")
    hours = half.total_seconds() / 3600
    fig.suptitle(f"Process CPU and writes around each subject's largest write sample "
                 f"(±{hours:g} h)", x=0.01, ha="left", fontsize=12, fontweight="bold",
                 color=INK_PRIMARY)
    return fig


def _runtime(gid: str, subjects: dict | None) -> str:
    """Runtime of a series, whether it is keyed by raw gateway_id or display name."""
    for s in (subjects or {}).values():
        if str(gid) in (s.gateway_id, s.display):
            return (s.runtime or "").strip().lower()
    return ""


def vsz_rss_ratio(process: pd.DataFrame, subjects: dict | None = None,
                  resample: str | None = DEFAULT_RESAMPLE, figsize=(11, 3.6)):
    """Per-row VSZ/RSS over time, with each runtime's expected band shaded (KPI-8).

    The band comes from EXPECTED_VSZ_RSS for the subject's runtime, in that
    subject's colour, so a reader can see on which days each subject sits
    inside its expected footprint rather than only whether the window mean does.
    """
    fig = timeseries(process, "vsz_rss_ratio", "VSZ / RSS ratio (KPI-8)", "x",
                     subjects, resample=resample, figsize=figsize)
    ax = fig.axes[0]
    if process.empty or "vsz_rss_ratio" not in process:
        return fig
    colors = color_map(sorted(process["gateway_id"].dropna().unique().tolist()))
    for gid, color in colors.items():
        band = EXPECTED_VSZ_RSS.get(_runtime(gid, subjects))
        if band is None:
            continue
        ax.axhspan(*band, color=color, alpha=0.12, linewidth=0, zorder=0)
        name = {"cpython": "CPython", "nuitka": "Nuitka"}[_runtime(gid, subjects)]
        ax.annotate(f"expected {name} {band[0]:g}–{band[1]:g}×", (1.0, band[1]),
                    xycoords=("axes fraction", "data"),
                    xytext=(6, -2), textcoords="offset points", va="top", fontsize=8,
                    color=INK_SECONDARY)
    return fig


def rss_growth(process: pd.DataFrame, subjects: dict | None = None,
               resample: str | None = DEFAULT_RESAMPLE, figsize=(11, 3.6)):
    """RSS change since each subject's first sample, with the KPI-9 fit (brief §6).

    Plotting the change rather than absolute RSS puts subjects of very different
    footprint on one readable scale, in one unit. The dashed line is the same
    least-squares fit KPI-9 reports (RSS against hours since the first sample),
    labelled with its slope and R², so the figure shows both the rate and how
    well a straight line describes the series.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    if process.empty or "mem_rss_kb" not in process:
        _finish(ax, "RSS change since first sample (KPI-9)", "kB", 0)
        return fig
    colors = color_map(sorted(process["gateway_id"].dropna().unique().tolist()))
    n = 0
    for gid, group in process.groupby("gateway_id", sort=True, dropna=True):
        sub = group[["timestamp", "mem_rss_kb"]].dropna().sort_values("timestamp")
        if len(sub) < 2:
            continue
        hours = (sub["timestamp"] - sub["timestamp"].iloc[0]).dt.total_seconds() / 3600
        if hours.iloc[-1] == 0:
            continue
        rss = sub["mem_rss_kb"].to_numpy(float)
        slope, intercept = np.polyfit(hours.to_numpy(float), rss, 1)
        fitted = slope * hours.to_numpy(float) + intercept
        ss_tot = float(((rss - rss.mean()) ** 2).sum())
        r2 = 1 - float(((rss - fitted) ** 2).sum()) / ss_tot if ss_tot else float("nan")
        base = rss[0]

        series = (sub["mem_rss_kb"] - base).set_axis(sub["timestamp"])
        if resample:
            series = series.resample(resample).mean()
        ax.plot(series.index, series.to_numpy(), color=colors[gid],
                label=_label(gid, subjects), solid_capstyle="round")
        ax.plot(sub["timestamp"], fitted - base, color=colors[gid], linewidth=1,
                linestyle=(0, (4, 3)))
        ax.annotate(f"{slope:+.2f} kB/h · R² {r2:.2f}", (sub["timestamp"].iloc[-1],
                    fitted[-1] - base), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_SECONDARY)
        n += 1
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    _finish(ax, "RSS change since first sample (KPI-9), dashed = least-squares fit",
            "Δ mem_rss_kb (kB)", n)
    return fig


def daily_gpi(process: pd.DataFrame, subjects: dict | None = None,
              freq: str = "D", figsize=(11, 3.6)):
    """Per-period GIL pressure index, subjects side by side (KPI-11).

    Computed exactly as KPI-11 is, per period:
    mean(ctxt_vol_delta) / max(mean(ctxt_nonvol_delta), 1). Each runtime's
    expectation from EXPECTED_GPI is drawn in that subject's colour: a shaded
    band for a bounded range, a dashed line for an open lower bound.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    needed = ["gateway_id", "timestamp", "ctxt_vol_delta", "ctxt_nonvol_delta"]
    if process.empty or not set(needed) <= set(process.columns):
        _finish(ax, "GIL pressure index (KPI-11)", "index", 0)
        return fig
    sub = process[needed].assign(period=process["timestamp"].dt.floor(freq))
    grouped = sub.groupby(["gateway_id", "period"])
    gpi = (grouped["ctxt_vol_delta"].mean()
           / grouped["ctxt_nonvol_delta"].mean().clip(lower=1)).rename("gpi").reset_index()
    gpi = gpi.dropna()
    if gpi.empty:
        _finish(ax, "GIL pressure index (KPI-11)", "index", 0)
        return fig

    gateways = sorted(gpi["gateway_id"].unique().tolist())
    colors = color_map(gateways)
    periods = sorted(gpi["period"].unique())
    x = np.arange(len(periods))
    width = 0.8 / max(len(gateways), 1) * 0.9   # leaves the 2px gap between bars
    for i, gid in enumerate(gateways):
        values = gpi[gpi["gateway_id"] == gid].set_index("period")["gpi"].reindex(periods)
        offset = (i - (len(gateways) - 1) / 2) * (width / 0.9)
        ax.bar(x + offset, values.to_numpy(), width=width, color=colors[gid],
               label=_label(gid, subjects))

    names = {"cpython": "CPython", "nuitka": "Nuitka"}
    for gid in gateways:
        runtime = _runtime(gid, subjects)
        if runtime not in EXPECTED_GPI:
            continue
        low, high = EXPECTED_GPI[runtime]
        if high is None:
            ax.axhline(low, color=colors[gid], linewidth=1.2, linestyle=(0, (4, 3)))
            text, y = f"expected {names[runtime]} > {low:g}", low
        else:
            ax.axhspan(low, high, color=colors[gid], alpha=0.12, linewidth=0, zorder=0)
            text, y = f"expected {names[runtime]} {low:g}–{high:g}", high
        ax.annotate(text, (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK_SECONDARY)

    unit = {"D": "day", "h": "hour", "W": "week"}.get(freq, "period")
    note = ""
    if len(gateways) == 2:
        wide = gpi.pivot(index="period", columns="gateway_id", values="gpi").dropna()
        if len(wide):
            a, b = gateways
            note = (f" — {_label(a, subjects)} lower on {int((wide[a] < wide[b]).sum())} "
                    f"of {len(wide)} {unit}s")
    top = max(float(gpi["gpi"].max()), max(lo for lo, _ in EXPECTED_GPI.values()))
    ax.set_ylim(0, top * 1.15)
    step = max(1, len(periods) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([pd.Timestamp(p).strftime("%m-%d") for p in periods[::step]],
                       rotation=0)
    ax.grid(axis="x", visible=False)
    per = {"day": "daily", "hour": "hourly", "week": "weekly"}.get(unit, f"per-{freq}")
    _finish(ax, f"GIL pressure index (KPI-11), {per}{note}",
            "vol / max(nonvol, 1)", len(gateways))
    return fig


def cumulative_count(frame: pd.DataFrame, column: str, title: str, ylabel: str,
                     subjects: dict | None = None, figsize=(11, 3.6)):
    """Running total of a sparse event counter, with a marker on every event.

    For counters that are zero almost always (major page faults, KPI-12b): a
    rate time series is a flat line at zero, while a cumulative step shows when
    each event happened and how many there were in total. Missing deltas count
    as no events, and the total is direct-labelled at the end of each series.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    if frame.empty or column not in frame or frame[column].dropna().empty:
        _finish(ax, title, ylabel, 0)
        return fig
    gateways = sorted(frame["gateway_id"].dropna().unique().tolist())
    colors = color_map(gateways)
    for gid in gateways:
        sub = frame[frame["gateway_id"] == gid].sort_values("timestamp")
        events = sub[column].fillna(0)
        total = events.cumsum()
        ax.step(sub["timestamp"], total.to_numpy(), where="post", color=colors[gid],
                label=_label(gid, subjects))
        hits = events > 0
        # A surface ring keeps overlapping markers distinct.
        ax.scatter(sub.loc[hits, "timestamp"], total[hits], s=36, color=colors[gid],
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        n_hits = int(hits.sum())
        ax.annotate(f"{total.iloc[-1]:g} in {n_hits} sample{'' if n_hits == 1 else 's'}",
                    (sub["timestamp"].iloc[-1], total.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK_SECONDARY)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(mdates.AutoDateLocator()))
    _finish(ax, title, ylabel, len(gateways))
    return fig


def daily_mean_ci(frame: pd.DataFrame, column: str, title: str, ylabel: str,
                  subjects: dict | None = None, freq: str = "D", figsize=(11, 3.6),
                  value_fmt: str = ".3g"):
    """Per-period mean with a 95% confidence interval, plus the window mean.

    For a KPI defined as a mean of per-sample values (e.g. KPI-13): each bar is
    the KPI formula applied to one period, the error bar is 1.96 × the standard
    error of that mean, and the dashed line is the formula over the whole window,
    which is the value the KPI table reports. Unlike daily_bars (±1 std), the
    interval measures how precisely the mean is known, not how widely individual
    samples scatter, so non-overlapping intervals mean a real difference.
    """
    use_style()
    fig, ax = plt.subplots(figsize=figsize)
    sub = frame[["gateway_id", "timestamp", column]].dropna() if column in frame else frame
    if sub.empty:
        _finish(ax, title, ylabel, 0)
        return fig
    stats = (sub.assign(period=sub["timestamp"].dt.floor(freq))
                .groupby(["gateway_id", "period"])[column]
                .agg(mean="mean", std="std", n="count").reset_index())
    stats["ci"] = 1.96 * stats["std"] / np.sqrt(stats["n"])
    gateways = sorted(stats["gateway_id"].unique().tolist())
    colors = color_map(gateways)
    periods = sorted(stats["period"].unique())
    x = np.arange(len(periods))
    width = 0.8 / max(len(gateways), 1) * 0.9   # leaves the 2px gap between bars
    for i, gid in enumerate(gateways):
        s = stats[stats["gateway_id"] == gid].set_index("period").reindex(periods)
        offset = (i - (len(gateways) - 1) / 2) * (width / 0.9)
        ax.bar(x + offset, s["mean"].to_numpy(), width=width, color=colors[gid],
               label=_label(gid, subjects), yerr=s["ci"].to_numpy(),
               error_kw={"elinewidth": 1, "ecolor": INK_SECONDARY, "capsize": 2})
        window = float(sub.loc[sub["gateway_id"] == gid, column].mean())
        ax.axhline(window, color=colors[gid], linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"window {window:{value_fmt}}", (1.0, window),
                    xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8,
                    color=INK_SECONDARY)

    unit = {"D": "day", "h": "hour", "W": "week"}.get(freq, "period")
    note = ""
    if len(gateways) == 2:
        wide = stats.pivot(index="period", columns="gateway_id", values="mean").dropna()
        if len(wide):
            a, b = gateways
            note = (f" — {_label(a, subjects)} lower on {int((wide[a] < wide[b]).sum())} "
                    f"of {len(wide)} {unit}s")
    step = max(1, len(periods) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([pd.Timestamp(p).strftime("%m-%d") for p in periods[::step]],
                       rotation=0)
    ax.grid(axis="x", visible=False)
    per = {"day": "daily", "hour": "hourly", "week": "weekly"}.get(unit, f"per-{freq}")
    _finish(ax, f"{title}, {per} mean ± 95% CI{note}", ylabel, len(gateways))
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
