"""Pipeline orchestration — the single definition of the ETL every entry point runs.

The CLI, the HTML report and the generated notebook all call these functions, so
the notebook is a faithful, re-runnable transcript of what the CLI did rather
than a parallel implementation that can drift.

    discover -> load -> validate -> [aggregate] -> clean -> join -> KPIs -> figures -> exports

`aggregate` runs only when a granularity is given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import clean, discover, kpi, load, plots, subjects as subjects_mod
from .constants import CPU_SPIKE_PCT, DEFAULT_RESAMPLE, INTERVAL
from .validate import run_all as validate_all


@dataclass
class Panel:
    """One metric rendered as a set of figures."""

    name: str
    frame: str            # "system" | "process" | "joined"
    column: str
    title: str
    ylabel: str
    kinds: tuple[str, ...] = ("timeseries", "daily")
    # Draw the time series as one panel per subject, each on its own y-scale.
    # For metrics whose subjects differ by orders of magnitude, where a shared
    # axis flattens the smaller series into its baseline.
    multiples: bool = False


PANELS: list[Panel] = [
    Panel("process_cpu", "process", "cpu_pct", "Process CPU (KPI-2)", "%",
          ("timeseries", "daily", "distribution")),
    Panel("process_rss", "process", "mem_rss_kb", "Process RSS (KPI-3)", "kB",
          ("timeseries", "daily", "distribution")),
    Panel("write_delta", "process", "io_write_delta_bytes",
          "Process write bytes per sample (KPI-4)", "B/sample"),
    Panel("ctxt_vol", "process", "ctxt_vol_delta",
          "Voluntary context switches per sample (KPI-10)", "switches/sample",
          ("timeseries", "daily", "distribution")),
    Panel("ctxt_nonvol", "process", "ctxt_nonvol_delta",
          "Involuntary context switches per sample (KPI-11)", "switches/sample"),
    Panel("page_faults_min", "process", "page_fault_min_rate",
          "Minor page-fault rate (KPI-12)", "faults/s", multiples=True),
    Panel("threads", "process", "threads", "Thread count", "threads"),
    Panel("process_vsz", "process", "mem_vsz_kb", "Process virtual memory (VSZ, KPI-8)", "kB"),
    # The time series is plots.vsz_rss_ratio, which adds the expected bands.
    Panel("vsz_rss_ratio", "process", "vsz_rss_ratio", "VSZ / RSS ratio (KPI-8)", "x",
          ("daily",)),
    Panel("system_cpu", "system", "cpu_all_pct", "System CPU (all cores)", "%"),
    Panel("temperature", "system", "temp_celsius", "CPU temperature (KPI-15)", "degC"),
    Panel("energy_delta", "system", "energy_est_delta_wh",
          "Modelled energy per sample (KPI-5)", "Wh/sample"),
    Panel("mem_used_pct", "system", "mem_used_pct", "System memory used", "%"),
    Panel("load_1m", "system", "load_1m", "Load average (1 min)", "-"),
    Panel("core_imbalance", "system", "core_imbalance",
          "Per-core imbalance (std across cores)", "% std", ("timeseries",)),
    Panel("mem_pressure", "system", "mem_pressure_index",
          "Memory pressure index", "-", ("timeseries",)),
    Panel("load_drift", "system", "load_drift",
          "Load drift (load_15m - load_1m)", "-", ("timeseries",)),
    Panel("background_cpu", "joined", "background_pct",
          "Background CPU (system CPU - firmware share)", "% of 4 cores"),
]


@dataclass
class Result:
    """Everything one pipeline run produced, ready to export or plot."""

    files: list = field(default_factory=list)
    raw_system: pd.DataFrame = field(default_factory=pd.DataFrame)
    raw_process: pd.DataFrame = field(default_factory=pd.DataFrame)
    system: pd.DataFrame = field(default_factory=pd.DataFrame)
    process: pd.DataFrame = field(default_factory=pd.DataFrame)
    joined: pd.DataFrame = field(default_factory=pd.DataFrame)
    rejected_system: pd.DataFrame = field(default_factory=pd.DataFrame)
    rejected_process: pd.DataFrame = field(default_factory=pd.DataFrame)
    findings: pd.DataFrame = field(default_factory=pd.DataFrame)
    kpis: pd.DataFrame = field(default_factory=pd.DataFrame)
    comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    subjects: dict = field(default_factory=dict)
    reports: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def clean_report_frame(self) -> pd.DataFrame:
        frames = [r.to_frame() for r in self.reports]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def run(
    data_root: Path | str,
    dataset: str | None = None,
    start=None,
    end=None,
    subject_overrides: dict | None = None,
    config_path: Path | str = subjects_mod.DEFAULT_CONFIG,
    cpu_threshold: float = CPU_SPIKE_PCT,
    interactive: bool | None = None,
    include_archived: bool = False,
    granularity=None,
    only: list[str] | None = None,
) -> Result:
    """Run the full ETL and KPI computation in process.

    `granularity` (e.g. "1m") aggregates samples into wall-clock buckets of that
    width before cleaning; None keeps the raw samples.

    `only` (from `subjects.select_keys`) restricts the run to those gateways:
    other datasets are skipped and other gateways' rows dropped, so they are
    never prompted for.
    """
    width = load.parse_granularity(granularity)
    interval = width.total_seconds() if width is not None else INTERVAL
    result = Result(params={
        "data_root": str(data_root), "dataset": dataset,
        "start": str(start) if start else None, "end": str(end) if end else None,
        "cpu_threshold": cpu_threshold,
        "granularity": str(granularity) if width is not None else None,
        "only": ", ".join(only) if only else None,
    })

    # 1. discover
    files = discover.scan_root(Path(data_root), include_archived=include_archived)
    start_date = pd.Timestamp(start).date() if start else None
    end_date = pd.Timestamp(end).date() if end else None
    files = discover.select(files, dataset=dataset, start=start_date, end=end_date)
    files = subjects_mod.filter_files(files, only)
    result.files = files
    if not files:
        raise FileNotFoundError(f"no pyemon CSVs matched under {data_root}")

    # 2. load + trim to the requested range
    result.raw_system = subjects_mod.filter_rows(
        load.trim_range(load.load_many(files, "system"), start, end), only)
    result.raw_process = subjects_mod.filter_rows(
        load.trim_range(load.load_many(files, "process"), start, end), only)

    # 3. validate the raw frames — findings are reported, never cleaned away
    result.findings = validate_all(result.raw_system, result.raw_process,
                                   aggregated=width is not None)

    # 3b. resolve subjects and collapse gateway_id spellings *before* cleaning,
    #     so a gateway that spells its id differently across datasets is one
    #     series and its system and process rows still join.
    gateways = sorted(set(result.raw_system["gateway_id"].dropna())
                      | set(result.raw_process["gateway_id"].dropna()))
    result.subjects = subjects_mod.resolve(
        [str(g) for g in gateways], overrides=subject_overrides,
        config_path=config_path, interactive=interactive)
    result.raw_system = subjects_mod.canonicalize(result.raw_system, result.subjects)
    result.raw_process = subjects_mod.canonicalize(result.raw_process, result.subjects)

    # 3c. optionally aggregate into wall-clock buckets — after canonicalize, so
    #     every spelling of one gateway lands in the same bucket. raw_* stay
    #     un-aggregated, for inspection.
    system_in, process_in = result.raw_system, result.raw_process
    if width is not None:
        system_in = load.aggregate(system_in, "system", width)
        process_in = load.aggregate(process_in, "process", width)

    # 4. clean; process rows inherit the system CSV's dropped timestamps
    system, rejected_sys, sys_report = clean.clean_system(system_in, cpu_threshold, interval)
    process, rejected_proc, proc_report = clean.clean_process(
        process_in, rejected_sys, cpu_threshold, interval)
    if width is not None:
        for rep, raw, agg in ((sys_report, result.raw_system, system_in),
                              (proc_report, result.raw_process, process_in)):
            rep.notes.append(f"aggregated {len(raw):,} samples into {len(agg):,} "
                             f"{granularity} buckets before cleaning; row counts are buckets")
    result.reports = [sys_report, proc_report]
    result.rejected_system, result.rejected_process = rejected_sys, rejected_proc

    # 5. join and derive the supplementary §7 metrics
    joined = clean.join(system, process, interval)
    system, joined = kpi.add_supplementary(system, joined)
    process = kpi.add_process_supplementary(process, interval)
    result.system, result.process, result.joined = system, process, joined

    # 6. KPIs
    result.kpis = kpi.compute(system, process, joined, interval=interval)
    result.comparison = kpi.compare(result.kpis, result.subjects)
    return result


def build_figures(result: Result, outdir: Path | str,
                  formats: tuple[str, ...] = ("png", "svg"),
                  resample: str | None = DEFAULT_RESAMPLE,
                  panels: list[Panel] | None = None) -> list[dict]:
    """Render every panel plus the four cross-cutting figures (brief §8)."""
    outdir = Path(outdir)
    frames = {"system": result.system, "process": result.process, "joined": result.joined}
    made: list[dict] = []

    for panel in (panels or PANELS):
        frame = frames[panel.frame]
        if frame.empty or panel.column not in frame or frame[panel.column].isna().all():
            continue
        if "timeseries" in panel.kinds:
            draw = plots.timeseries_multiples if panel.multiples else plots.timeseries
            fig = draw(frame, panel.column, panel.title, panel.ylabel,
                       result.subjects, resample=resample)
            made.append({"name": f"{panel.name}_timeseries", "title": panel.title,
                         "paths": plots.save(fig, outdir, f"{panel.name}_timeseries", formats)})
        if "daily" in panel.kinds:
            fig = plots.daily_bars(frame, panel.column, panel.title, panel.ylabel,
                                   result.subjects)
            made.append({"name": f"{panel.name}_daily", "title": f"{panel.title} — daily",
                         "paths": plots.save(fig, outdir, f"{panel.name}_daily", formats)})
        if "distribution" in panel.kinds:
            fig = plots.distribution(frame, panel.column, panel.title, panel.ylabel,
                                     result.subjects)
            made.append({"name": f"{panel.name}_distribution",
                         "title": f"{panel.title} — distribution",
                         "paths": plots.save(fig, outdir, f"{panel.name}_distribution", formats)})

    if not result.joined.empty:
        fig = plots.scatter_process_vs_system(result.joined, result.subjects)
        made.append({"name": "scatter_cpu", "title": "Process CPU vs system CPU",
                     "paths": plots.save(fig, outdir, "scatter_cpu", formats)})
    if not result.process.empty and "cpu_per_write_byte" in result.process \
            and result.process["cpu_per_write_byte"].notna().any():
        fig = plots.daily_mean_ci(result.process, "cpu_per_write_byte",
                                  "CPU cost per write byte (KPI-13)", "%·s / B",
                                  result.subjects, value_fmt=".5f")
        made.append({"name": "cpu_per_write_byte_daily",
                     "title": "CPU cost per write byte (KPI-13), daily mean ± 95% CI",
                     "paths": plots.save(fig, outdir, "cpu_per_write_byte_daily", formats)})
    if not result.process.empty and result.process["page_fault_maj_delta"].notna().any():
        fig = plots.cumulative_count(result.process, "page_fault_maj_delta",
                                     "Major page faults, cumulative (KPI-12b)", "faults")
        made.append({"name": "page_faults_maj_cumulative",
                     "title": "Major page faults, cumulative (KPI-12b)",
                     "paths": plots.save(fig, outdir, "page_faults_maj_cumulative", formats)})
    if not result.process.empty and result.process["ctxt_vol_delta"].notna().any():
        fig = plots.daily_gpi(result.process, result.subjects)
        made.append({"name": "gpi_daily", "title": "GIL pressure index (KPI-11), daily",
                     "paths": plots.save(fig, outdir, "gpi_daily", formats)})
    if not result.process.empty and (result.process["io_write_delta_bytes"] > 0).any():
        fig = plots.size_distribution(result.process, "io_write_delta_bytes",
                                      "Write size distribution (KPI-4, KPI-14)",
                                      result.subjects)
        made.append({"name": "write_size_distribution",
                     "title": "Write size distribution (KPI-4, KPI-14)",
                     "paths": plots.save(fig, outdir, "write_size_distribution", formats)})
    if not result.process.empty and result.process["mem_rss_kb"].notna().any():
        fig = plots.rss_growth(result.process, result.subjects, resample=resample)
        made.append({"name": "rss_growth", "title": "RSS change since first sample (KPI-9)",
                     "paths": plots.save(fig, outdir, "rss_growth", formats)})
    if not result.process.empty and "vsz_rss_ratio" in result.process:
        fig = plots.vsz_rss_ratio(result.process, result.subjects, resample=resample)
        made.append({"name": "vsz_rss_ratio_timeseries", "title": "VSZ / RSS ratio (KPI-8)",
                     "paths": plots.save(fig, outdir, "vsz_rss_ratio_timeseries", formats)})
    if not result.joined.empty and "background_pct" in result.joined:
        fig = plots.cpu_decomposition(result.joined, result.subjects)
        made.append({"name": "cpu_decomposition",
                     "title": "Mean system CPU, split into firmware and background",
                     "paths": plots.save(fig, outdir, "cpu_decomposition", formats)})
    # Daily CoV is the per-day evidence for the CoV KPIs; daily_bars shows
    # absolute std, which a lower mean shrinks on its own.
    for name, column, title, nonzero in (
            ("process_cpu_cov_daily", "cpu_pct", "Process CPU variability (KPI-6)", False),
            ("write_cov_daily", "io_write_delta_bytes", "Write regularity (KPI-14)", True)):
        if result.process.empty or column not in result.process \
                or result.process[column].isna().all():
            continue
        fig = plots.daily_cov(result.process, column, title, result.subjects, nonzero=nonzero)
        made.append({"name": name, "title": f"{title} — daily CoV",
                     "paths": plots.save(fig, outdir, name, formats)})
    if not result.process.empty and result.process["io_write_delta_bytes"].notna().any():
        fig = plots.burst_context(result.process, result.subjects)
        made.append({"name": "write_burst_context",
                     "title": "Process CPU and writes around the largest write burst",
                     "paths": plots.save(fig, outdir, "write_burst_context", formats)})
    if not result.system.empty:
        fig = plots.cumulative_energy(result.system, result.subjects)
        made.append({"name": "cumulative_energy", "title": "Cumulative modelled energy",
                     "paths": plots.save(fig, outdir, "cumulative_energy", formats)})
    if "ratio" in result.comparison:
        fig = plots.kpi_bars(result.comparison)
        made.append({"name": "kpi_ratio", "title": "KPI ratio",
                     "paths": plots.save(fig, outdir, "kpi_ratio", formats)})
    return made


def export_tables(result: Result, outdir: Path | str,
                  formats: tuple[str, ...] = ("csv", "parquet")) -> list[Path]:
    """Write the cleaned frames and KPI tables next to the figures."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tables = {
        "system_clean": result.system, "process_clean": result.process,
        "joined_clean": result.joined, "kpis": result.kpis,
        "kpi_comparison": result.comparison, "findings": result.findings,
        "clean_report": result.clean_report_frame,
    }
    for name, frame in tables.items():
        if frame is None or frame.empty:
            continue
        for fmt in formats:
            path = outdir / f"{name}.{fmt}"
            if fmt == "csv":
                frame.to_csv(path, index=False)
            elif fmt == "parquet":
                # Parquet needs homogeneous columns; object columns holding NA
                # from schema adaptation are cast to string first.
                frame.copy().astype(
                    {c: "string" for c in frame.columns
                     if frame[c].dtype == object}).to_parquet(path, index=False)
            else:
                raise ValueError(f"unsupported table format: {fmt}")
            written.append(path)
    return written
