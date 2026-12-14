"""Stage 4 — KPI definitions (brief §6) and supplementary metrics (brief §7).

Each KPI is a registry entry carrying its formula, unit and expected direction,
so the CLI, the HTML report and the generated notebook all compute the same
thing from the same definition. KPIs are computed on the *cleaned* frames.

A KPI whose source column was never recorded by the collector generation in the
window returns NaN — it is reported as unavailable rather than as zero.

`dt` in the formulas is the sample interval: the collector's INTERVAL, or the
bucket width when the frames were aggregated (`--granularity`). Delta columns
are summed per bucket, so dividing by `dt` still yields a per-second rate, and
a "per sample" KPI is then per bucket.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import INTERVAL, NUM_CPUS, T_BASELINE_C


@dataclass(frozen=True)
class KPI:
    key: str
    name: str
    unit: str
    source: str                 # "system" | "process" | "joined"
    better: str | None          # "lower" | "higher" | None (no expectation)
    formula: str
    description: str
    func: Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame, float], float]


def _mean(series: pd.Series) -> float:
    series = pd.to_numeric(series, errors="coerce").dropna()
    return float(series.mean()) if len(series) else float("nan")


def _nonzero(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce").dropna()
    return series[series > 0]


def _cov(series: pd.Series) -> float:
    """Coefficient of variation, sample std over mean."""
    series = pd.to_numeric(series, errors="coerce").dropna()
    if len(series) < 2 or series.mean() == 0:
        return float("nan")
    return float(series.std(ddof=1) / series.mean())


def _slope_per_hour(df: pd.DataFrame, column: str) -> float:
    """Least-squares slope of `column` against hours since the first sample."""
    sub = df[["timestamp", column]].dropna()
    if len(sub) < 2:
        return float("nan")
    hours = (sub["timestamp"] - sub["timestamp"].iloc[0]).dt.total_seconds() / 3600.0
    if hours.iloc[-1] == 0:
        return float("nan")
    return float(np.polyfit(hours.to_numpy(float), sub[column].to_numpy(float), 1)[0])


KPIS: list[KPI] = [
    KPI("kpi2", "Process CPU utilisation", "%", "process", "lower",
        "mean(cpu_pct)",
        "Direct indicator of interpreter overhead.",
        lambda s, p, j, dt: _mean(p["cpu_pct"])),

    KPI("kpi3", "Process resident memory", "kB", "process", None,
        "mean(mem_rss_kb)",
        "Physical RAM held by the process. Nuitka bundles its own runtime, so a "
        "higher RSS at lower CPU is expected rather than anomalous.",
        lambda s, p, j, dt: _mean(p["mem_rss_kb"])),

    KPI("kpi4", "I/O write rate", "B/s", "process", None,
        "mean(io_write_delta_bytes[>0]) / dt",
        "Should be near-equal between subjects running the same workload; "
        "divergence means a code-path difference between the builds.",
        lambda s, p, j, dt: _mean(_nonzero(p["io_write_delta_bytes"])) / dt),

    KPI("kpi5", "Estimated energy per sample", "Wh/sample", "system", "lower",
        "mean(energy_est_delta_wh)",
        "Model-based; comparable across subjects because both use the same model.",
        lambda s, p, j, dt: _mean(s["energy_est_delta_wh"])),

    KPI("kpi6", "Process CPU variability (CoV)", "-", "process", "lower",
        "std(cpu_pct) / mean(cpu_pct)",
        "Execution determinism. Expected higher for CPython (dispatch, GC, GIL); "
        "those mechanisms are not measured here.",
        lambda s, p, j, dt: _cov(p["cpu_pct"])),

    KPI("kpi7", "System overhead ratio", "x", "joined", "lower",
        f"{NUM_CPUS} * mean(cpu_all_pct) / mean(cpu_pct), filtered to cpu_pct > 0.1",
        "Total system CPU per unit of process CPU, both in core-% (cpu_all_pct "
        "is % of all cores, cpu_pct % of one). 1 means the process is all the "
        "load. Captures all background activity, so it is only meaningful when "
        "that background is stable.",
        lambda s, p, j, dt: (
            NUM_CPUS * _mean(j.loc[j["cpu_pct"] > 0.1, "cpu_all_pct"])
            / _mean(j.loc[j["cpu_pct"] > 0.1, "cpu_pct"])
            if not j.empty else float("nan"))),

    KPI("kpi8", "VSZ / RSS ratio", "x", "process", None,
        "mean(mem_vsz_kb / mem_rss_kb) per row",
        "Virtual-to-physical footprint. CPython maps a large address space "
        "(~11-12x); Nuitka standalone maps fewer regions (~7-9x).",
        lambda s, p, j, dt: _mean(p["mem_vsz_kb"] / p["mem_rss_kb"].replace(0, np.nan))),

    KPI("kpi9", "RSS growth rate", "kB/hour", "process", "lower",
        "slope(mem_rss_kb, elapsed_hours)",
        "Near zero means stable memory; a sustained positive slope is a leak.",
        lambda s, p, j, dt: _slope_per_hour(p, "mem_rss_kb")),

    KPI("kpi10", "Voluntary context-switch rate", "1/s", "process", "lower",
        "mean(ctxt_vol_delta) / dt",
        "Rate of voluntary CPU yields (waits on I/O, timers, locks). Both builds "
        "keep the GIL, so any difference is expected to be modest.",
        lambda s, p, j, dt: _mean(p["ctxt_vol_delta"]) / dt),

    KPI("kpi11", "GIL pressure index", "-", "process", "lower",
        "mean(ctxt_vol_delta) / max(mean(ctxt_nonvol_delta), 1)",
        "Voluntary over involuntary switches: high means mostly blocked rather "
        "than preempted. Exploratory; it cannot isolate GIL contention.",
        lambda s, p, j, dt: _mean(p["ctxt_vol_delta"]) / max(_mean(p["ctxt_nonvol_delta"]), 1.0)),

    KPI("kpi12", "Minor page-fault rate", "1/s", "process", "lower",
        "mean(page_fault_min_delta) / dt",
        "How often the process maps fresh pages from the kernel; not a direct "
        "count of allocations.",
        lambda s, p, j, dt: _mean(p["page_fault_min_delta"]) / dt),

    KPI("kpi12b", "Major page-fault rate", "1/s", "process", "lower",
        "mean(page_fault_maj_delta) / dt",
        "Near zero in steady state for both subjects; any sustained nonzero "
        "value means memory pressure is causing disk reads.",
        lambda s, p, j, dt: _mean(p["page_fault_maj_delta"]) / dt),

    KPI("kpi13", "CPU cost per write byte", "%*s/B", "process", "lower",
        "mean(cpu_pct * dt / io_write_delta_bytes), io_write_delta_bytes > 0",
        "CPU normalised by actual I/O output — a runtime efficiency ratio.",
        lambda s, p, j, dt: _mean(
            (p.loc[p["io_write_delta_bytes"] > 0, "cpu_pct"] * dt)
            / p.loc[p["io_write_delta_bytes"] > 0, "io_write_delta_bytes"])),

    KPI("kpi14", "Write regularity (CoV)", "-", "process", "lower",
        "std(io_write_delta_bytes[>0]) / mean(io_write_delta_bytes[>0])",
        "Consistency of write burst size. Hypothesis: GC pauses widen the spread "
        "under CPython; GC is not measured here.",
        lambda s, p, j, dt: _cov(_nonzero(p["io_write_delta_bytes"]))),

    KPI("kpi15", "Thermal delta", "degC above baseline", "system", "lower",
        f"mean(temp_celsius) - {T_BASELINE_C}",
        "Sustained thermal load above the idle baseline; should track KPI-2.",
        lambda s, p, j, dt: _mean(s["temp_celsius"]) - T_BASELINE_C),
]

BY_KEY = {k.key: k for k in KPIS}


def compute_one(kpi: KPI, system: pd.DataFrame, process: pd.DataFrame,
                joined: pd.DataFrame, interval: float = INTERVAL) -> float:
    """Evaluate one KPI, returning NaN if its inputs are missing entirely."""
    frame = {"system": system, "process": process, "joined": joined}[kpi.source]
    if frame.empty:
        return float("nan")
    try:
        return float(kpi.func(system, process, joined, interval))
    except (KeyError, ZeroDivisionError, ValueError, TypeError):
        return float("nan")


def compute(system: pd.DataFrame, process: pd.DataFrame, joined: pd.DataFrame,
            keys: list[str] | None = None, interval: float = INTERVAL) -> pd.DataFrame:
    """Compute every KPI per gateway. Returns one row per (kpi, gateway)."""
    selected = [BY_KEY[k] for k in keys] if keys else KPIS
    gateways = sorted(set(system["gateway_id"].dropna()) | set(process["gateway_id"].dropna()))
    rows = []
    for gid in gateways:
        s = system[system["gateway_id"] == gid]
        p = process[process["gateway_id"] == gid]
        j = joined[joined["gateway_id"] == gid] if not joined.empty else joined
        for kpi in selected:
            rows.append({
                "kpi": kpi.key, "name": kpi.name, "unit": kpi.unit,
                "gateway_id": gid, "value": compute_one(kpi, s, p, j, interval),
                "samples": len({"system": s, "process": p, "joined": j}[kpi.source]),
                "better": kpi.better or "",
                "formula": kpi.formula,
            })
    return pd.DataFrame(rows)


def compare(kpi_table: pd.DataFrame, subjects: dict) -> pd.DataFrame:
    """Pivot the KPI table to one row per KPI with a per-subject column.

    With exactly two subjects, also emits the candidate/baseline ratio and a
    directional flag (brief §8.6): OK when the candidate (Nuitka) beats the
    baseline (CPython) in the KPI's `better` direction. Which subject is which
    comes from `Subject.runtime`, never from column order — the pivot sorts
    subject names alphabetically, which says nothing about the experiment.
    """
    if kpi_table.empty:
        return kpi_table
    table = kpi_table.copy()
    table["subject"] = table["gateway_id"].map(
        lambda g: subjects[str(g)].display if str(g) in subjects else str(g))
    # The pivot drops KPIs that are NaN for every subject, but a KPI whose source
    # column the collector generation never recorded belongs in the table as
    # "unavailable" rather than silently missing — so it is left-joined back on
    # from the registry, which also restores registry order (the pivot sorts
    # keys lexicographically, putting kpi10 ahead of kpi2).
    values = table.pivot_table(index="kpi", columns="subject", values="value",
                               aggfunc="first").reset_index()
    order = {k.key: i for i, k in enumerate(KPIS)}
    base = (table[["kpi", "name", "unit", "better"]].drop_duplicates("kpi")
                 .sort_values("kpi", key=lambda s: s.map(order)))
    wide = base.merge(values, on="kpi", how="left").reset_index(drop=True)
    cols = [c for c in wide.columns if c not in ("kpi", "name", "unit", "better")]
    if len(cols) == 2:
        baseline, candidate = _baseline_candidate(cols, subjects)
        wide = wide[["kpi", "name", "unit", "better", baseline, candidate]].copy()
        wide["ratio"] = wide[candidate] / wide[baseline]
        def flag(row):
            if row["better"] == "" or pd.isna(row[baseline]) or pd.isna(row[candidate]):
                return ""
            candidate_better = (row[candidate] < row[baseline] if row["better"] == "lower"
                                else row[candidate] > row[baseline])
            return "OK" if candidate_better else "unexpected"
        wide["flag"] = wide.apply(flag, axis=1)
        # Ratio numerator first, as kpi_bars titles it "cols[0] / cols[1]".
        wide.attrs["subject_columns"] = [candidate, baseline]
    return wide


def _baseline_candidate(cols: list[str], subjects: dict) -> tuple[str, str]:
    """Split two subject columns into (baseline CPython, candidate Nuitka) by runtime."""
    runtime = {s.display: (s.runtime or "").strip().lower() for s in subjects.values()}
    by_runtime = {runtime.get(c, ""): c for c in cols}
    if set(by_runtime) != {"cpython", "nuitka"}:
        found = ", ".join(f"{c!r}: {runtime.get(c) or 'no runtime'}" for c in cols)
        raise ValueError(
            "comparing two subjects needs one CPython and one Nuitka runtime in "
            f"subjects.yaml to know which is expected better; got {found}")
    return by_runtime["cpython"], by_runtime["nuitka"]


# --- supplementary time-series metrics (brief §7) -------------------------

def add_supplementary(system: pd.DataFrame, joined: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive the §7 plotting metrics as extra columns."""
    s = system.copy()
    cores = [f"cpu{i}_pct" for i in range(4)]
    if all(c in s for c in cores):
        s["core_imbalance"] = s[cores].std(axis=1, ddof=1)
    s["mem_pressure_index"] = (
        (s["mem_used_kb"] + s["swap_used_kb"].fillna(0) * 2) / s["mem_total_kb"])
    s["load_drift"] = s["load_15m"] - s["load_1m"]

    j = joined.copy()
    if not j.empty:
        write_mb = j["io_write_delta_bytes"] / 1e6
        j["energy_per_write_mb"] = (
            j["energy_est_delta_wh"] / write_mb.where(write_mb > 0))
        # cpu_all_pct is a percentage of all cores; the process cpu_pct is a
        # percentage of one core (pyemon: jiffies / HZ / INTERVAL * 100). The
        # firmware's share of system CPU is therefore cpu_pct / NUM_CPUS, and
        # everything else the system spent is background.
        j["firmware_sys_pct"] = j["cpu_pct"] / NUM_CPUS
        j["background_pct"] = j["cpu_all_pct"] - j["firmware_sys_pct"]
    return s, j


def add_process_supplementary(process: pd.DataFrame,
                              interval: float = INTERVAL) -> pd.DataFrame:
    """Derive per-row process plotting metrics as extra columns.

    `vsz_rss_ratio` is the per-row quantity KPI-8 averages; plotting it shows
    whether the window mean hides distinct levels (VSZ moves in steps).
    `page_fault_min_rate` is the per-row quantity KPI-12 averages, in faults/s:
    per-sample deltas depend on the sample interval (or --granularity bucket),
    a rate does not.
    """
    p = process.copy()
    if not p.empty and {"mem_vsz_kb", "mem_rss_kb"} <= set(p.columns):
        p["vsz_rss_ratio"] = p["mem_vsz_kb"] / p["mem_rss_kb"].replace(0, np.nan)
    if not p.empty and "page_fault_min_delta" in p:
        p["page_fault_min_rate"] = p["page_fault_min_delta"] / interval
    if not p.empty and {"cpu_pct", "io_write_delta_bytes"} <= set(p.columns):
        # The per-sample term KPI-13 averages; NaN where nothing was written.
        written = p["io_write_delta_bytes"].where(p["io_write_delta_bytes"] > 0)
        p["cpu_per_write_byte"] = p["cpu_pct"] * interval / written
    return p


def swap_pressure_frequency(system: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Fraction of samples with nonzero swap use, per gateway per period."""
    if system.empty:
        return pd.DataFrame()
    out = (system.assign(period=system["timestamp"].dt.floor(freq),
                         swapping=system["swap_used_kb"].fillna(0) > 0)
                 .groupby(["gateway_id", "period"])["swapping"].mean()
                 .reset_index(name="swap_pressure_frequency"))
    return out


def daily(frame: pd.DataFrame, column: str, freq: str = "D") -> pd.DataFrame:
    """Per-gateway mean +/- 1 std of `column` per period (brief §8.2)."""
    if frame.empty or column not in frame:
        return pd.DataFrame()
    grouped = (frame.assign(period=frame["timestamp"].dt.floor(freq))
                    .groupby(["gateway_id", "period"])[column])
    return grouped.agg(mean="mean", std="std", n="count").reset_index()
