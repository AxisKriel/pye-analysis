"""Stage 3 — cleaning, implemented as named, individually runnable steps.

Every rule here comes from the brief (§5 loading/cleaning, §9 spike and anomaly
filtering). The design goal is descriptiveness: each step *flags* rows with a
reason instead of silently dropping them, `apply_drops` removes the flagged rows
in one place, and `CleanReport` records how many rows each rule cost. Nothing is
dropped without appearing in the report.

Order matters. Sessions are detected before gaps, because a pyemon restart also
breaks the wall-clock grid for one row and would otherwise be double-counted as
a gap. Process rows are cleaned after system rows, because the process CSV has
no `gap_flag` and inherits the system CSV's dropped timestamps (brief §5.3).

`interval` is the sample interval: the collector's INTERVAL, or the bucket
width when the frames were aggregated with `load.aggregate` (`--granularity`).
The grid, the gap threshold and the join key all follow it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .constants import CPU_SPIKE_PCT, GRID_TOLERANCE_S, INTERVAL
from .schema import DELTA_COLUMNS

DROP_PREFIX = "drop_"


@dataclass
class CleanReport:
    """Row accounting for one cleaning run."""

    kind: str
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    nulled: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        rows = [{"stage": self.kind, "rule": rule, "rows": n, "action": "dropped"}
                for rule, n in self.dropped.items()]
        rows += [{"stage": self.kind, "rule": rule, "rows": n, "action": "set to NaN"}
                 for rule, n in self.nulled.items()]
        rows.append({"stage": self.kind, "rule": "rows in", "rows": self.rows_in,
                     "action": "loaded"})
        rows.append({"stage": self.kind, "rule": "rows out", "rows": self.rows_out,
                     "action": "kept"})
        return pd.DataFrame(rows)

    def __str__(self) -> str:
        kept = f"{self.rows_out}/{self.rows_in}"
        pct = 100 * self.rows_out / self.rows_in if self.rows_in else 0.0
        lines = [f"[{self.kind}] kept {kept} rows ({pct:.1f}%)"]
        lines += [f"    dropped {n:>7} rows  {rule}" for rule, n in self.dropped.items() if n]
        lines += [f"    NaN'd   {n:>7} cells  {rule}" for rule, n in self.nulled.items() if n]
        lines += [f"    note: {note}" for note in self.notes]
        return "\n".join(lines)


# --- individual steps -----------------------------------------------------

def mark_sessions(df: pd.DataFrame, interval: float = INTERVAL) -> pd.DataFrame:
    """Assign a `session_id` per gateway and flag each session's first row.

    A pyemon restart resets `energy_est_cumul_wh` to zero, so any decrease in
    that column starts a new session (brief §5.4). The system CSV carries the
    column; the process CSV does not, so there a PID change or a sample gap is
    the only restart evidence and sessions are split on gaps instead.
    """
    out = df.copy()
    out["session_id"] = 0
    if out.empty:
        out["session_start"] = pd.Series(dtype=bool)
        return out

    parts = []
    for _, group in out.groupby("gateway_id", sort=False, dropna=False):
        group = group.sort_values("timestamp").copy()
        if "energy_est_cumul_wh" in group and group["energy_est_cumul_wh"].notna().any():
            reset = group["energy_est_cumul_wh"] < group["energy_est_cumul_wh"].shift(1)
        else:
            elapsed = group["timestamp"].diff().dt.total_seconds()
            reset = elapsed > 2 * interval
        reset = reset.fillna(False)
        group["session_id"] = reset.cumsum().astype(int)
        group["session_start"] = reset | (group["session_id"] != group["session_id"].shift(1))
        parts.append(group)

    return pd.concat(parts).sort_index()


def grid_offset(timestamps: pd.Series, interval: float = INTERVAL) -> pd.Series:
    """Signed seconds from each timestamp to the nearest `interval` boundary."""
    epoch = timestamps.astype("datetime64[us]").astype("int64") / 1e6
    seconds = epoch % interval
    return seconds.where(seconds <= interval / 2, seconds - interval)


def snap_to_grid(timestamps: pd.Series, interval: float = INTERVAL) -> pd.Series:
    """Round timestamps to the nearest `interval` boundary.

    The snapped value is the join key: both gateways share one sample grid, but
    their stamps jitter by up to a second either side of it, so joining on the
    raw string would lose most rows while still being an exact-match join in
    every sense the brief intends (§2.2).
    """
    return timestamps.dt.round(pd.Timedelta(seconds=interval))


def mark_gaps(df: pd.DataFrame, interval: float = INTERVAL) -> pd.DataFrame:
    """Flag rows whose CPU jiffie delta spans more than one interval.

    Independent symptoms of the same problem (brief §5.3, §9):
      * `gap_flag == 1` — the collector itself saw a gap > 2x INTERVAL,
      * a timestamp off the :00/:30 wall-clock grid by more than
        GRID_TOLERANCE_S — the first row of a session lands wherever the
        service happened to start,
      * a sample spacing above 2x interval — a gap the collector missed
        because it was restarted across it,
      * `bucket_gap` — on aggregated frames, a gap between raw samples inside
        one bucket, detected by `load.aggregate` before the samples merged.
    """
    out = df.copy()
    if out.empty:
        out[f"{DROP_PREFIX}gap"] = pd.Series(dtype=bool)
        return out

    collector_flag = out.get("gap_flag", pd.Series(0, index=out.index)).fillna(0) == 1
    bucket_gap = out.get("bucket_gap", pd.Series(False, index=out.index)).fillna(False)

    off_grid = grid_offset(out["timestamp"], interval).abs() > GRID_TOLERANCE_S

    spacing = (out.sort_values(["gateway_id", "timestamp"])
                 .groupby("gateway_id", sort=False, dropna=False)["timestamp"]
                 .diff().dt.total_seconds())
    wide = spacing.reindex(out.index) > 2 * interval

    out["off_grid"] = off_grid
    out[f"{DROP_PREFIX}gap"] = (collector_flag | bucket_gap.astype(bool) | off_grid
                                | wide.fillna(False))
    return out


def mark_cpu_spikes(df: pd.DataFrame, column: str,
                    threshold: float = CPU_SPIKE_PCT) -> pd.DataFrame:
    """Flag rows above the CPU spike threshold (brief §9).

    These are jiffie-delta inflation at gap boundaries, not real load. In the
    process CSV this is the *only* way to catch a gap row, since that file has
    no gap_flag.
    """
    out = df.copy()
    out[f"{DROP_PREFIX}cpu_spike"] = (out[column] > threshold).fillna(False)
    return out


def null_pid_change_deltas(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """NaN the delta columns on rows where the PID changed (brief §9).

    pyemon already zeroes them on PID change, but a zero delta following a
    nonzero total is ambiguous with real idleness, so it is excluded rather
    than averaged in.
    """
    out = df.copy()
    if out.empty or "pid" not in out:
        return out, 0
    changed = out.groupby("gateway_id", sort=False, dropna=False)["pid"].transform(
        lambda s: s != s.shift(1)
    )
    changed &= out.groupby("gateway_id", sort=False, dropna=False).cumcount() > 0
    present = [c for c in DELTA_COLUMNS if c in out]
    out.loc[changed, present] = np.nan
    return out, int(changed.sum())


def null_session_start_deltas(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """NaN the delta columns on the first sample of each session (brief §5.4)."""
    out = df.copy()
    if out.empty or "session_start" not in out:
        return out, 0
    mask = out["session_start"].fillna(False)
    present = [c for c in DELTA_COLUMNS if c in out]
    out.loc[mask, present] = np.nan
    return out, int(mask.sum())


# Columns pyemon fills from the same /proc read as each delta column: one failed
# read zeroes them together. cpu_pct comes from /proc/<pid>/stat with the faults.
_SAME_READ = {
    "io_read_delta_bytes": ("io_write_delta_bytes",),
    "io_write_delta_bytes": ("io_read_delta_bytes",),
    "ctxt_vol_delta": ("ctxt_nonvol_delta",),
    "ctxt_nonvol_delta": ("ctxt_vol_delta",),
    "page_fault_min_delta": ("page_fault_maj_delta", "cpu_pct"),
    "page_fault_maj_delta": ("page_fault_min_delta", "cpu_pct"),
}


def null_sanitize_fallbacks(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """NaN isolated zero deltas bracketed by nonzero ones (brief §5.5).

    v1.5's `sanitize()` degrades an unreadable /proc value to the previous
    sample's total, which yields a delta of exactly 0 for that row. A single
    zero between two nonzero deltas may therefore be a fallback rather than
    real idleness.

    A zero only counts as a fallback when every counter from the same /proc
    read is also zero (`_SAME_READ`); otherwise that read demonstrably
    succeeded and the zero is real. A held total defers the increment to the
    next sample rather than losing it, so a real zero must not be dropped.
    """
    out = df.copy()
    counts: dict[str, int] = {}
    if out.empty:
        return out, counts
    for column in (c for c in DELTA_COLUMNS if c in out):
        by_gw = out.groupby("gateway_id", sort=False, dropna=False)[column]
        prev, nxt = by_gw.shift(1), by_gw.shift(-1)
        isolated = (out[column] == 0) & (prev > 0) & (nxt > 0)
        for sibling in (s for s in _SAME_READ[column] if s in out):
            isolated &= out[sibling] == 0
        counts[column] = int(isolated.sum())
        out.loc[isolated, column] = np.nan
    return out, counts


def drop_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(DROP_PREFIX)]


def apply_drops(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Remove every flagged row; return (kept, rejected, per-rule counts).

    Counts are per-rule and therefore overlap — one row can trip several rules.
    The kept/rejected split is the authoritative total.
    """
    flags = drop_columns(df)
    if not flags:
        return df, df.iloc[0:0], {}
    counts = {c.removeprefix(DROP_PREFIX): int(df[c].sum()) for c in flags}
    mask = df[flags].any(axis=1)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True), counts


# --- pipelines ------------------------------------------------------------

def clean_system(df: pd.DataFrame, cpu_threshold: float = CPU_SPIKE_PCT,
                 interval: float = INTERVAL
                 ) -> tuple[pd.DataFrame, pd.DataFrame, CleanReport]:
    """Run the full system-CSV cleaning sequence."""
    report = CleanReport(kind="system", rows_in=len(df))
    if df.empty:
        return df, df, report

    staged = mark_sessions(df, interval)
    staged = mark_gaps(staged, interval)
    staged = mark_cpu_spikes(staged, "cpu_all_pct", cpu_threshold)

    kept, rejected, counts = apply_drops(staged)
    report.dropped = {
        "gap / off-grid / restart row (§5.3)": counts.get("gap", 0),
        f"cpu_all_pct > {cpu_threshold} (§9)": counts.get("cpu_spike", 0),
    }
    report.rows_out = len(kept)
    sessions = int(kept["session_id"].max() + 1) if len(kept) else 0
    report.notes.append(f"{sessions} collector session(s) detected across all gateways")
    return kept, rejected, report


def clean_process(df: pd.DataFrame, dropped_timestamps: pd.DataFrame | None = None,
                  cpu_threshold: float = CPU_SPIKE_PCT, interval: float = INTERVAL
                  ) -> tuple[pd.DataFrame, pd.DataFrame, CleanReport]:
    """Run the full process-CSV cleaning sequence.

    `dropped_timestamps` is the system CSV's rejected rows: a process row whose
    (gateway_id, timestamp) matches one is inflated by the same jiffie-delta
    mechanism and goes with it (brief §5.3).
    """
    report = CleanReport(kind="process", rows_in=len(df))
    if df.empty:
        return df, df, report

    staged = mark_sessions(df, interval)
    staged = mark_cpu_spikes(staged, "cpu_pct", cpu_threshold)

    if dropped_timestamps is not None and not dropped_timestamps.empty:
        # Matched on the snapped grid, because the two CSVs' stamps for the same
        # sample can differ by a second.
        bad = set(zip(dropped_timestamps["gateway_id"],
                      snap_to_grid(dropped_timestamps["timestamp"], interval)))
        staged[f"{DROP_PREFIX}system_gap"] = [
            pair in bad
            for pair in zip(staged["gateway_id"], snap_to_grid(staged["timestamp"], interval))
        ]
    else:
        staged[f"{DROP_PREFIX}system_gap"] = False

    staged, n_pid = null_pid_change_deltas(staged)
    staged, n_session = null_session_start_deltas(staged)
    staged, n_sanitize = null_sanitize_fallbacks(staged)

    kept, rejected, counts = apply_drops(staged)
    report.dropped = {
        f"cpu_pct > {cpu_threshold} (§9)": counts.get("cpu_spike", 0),
        "timestamp dropped in system CSV (§5.3)": counts.get("system_gap", 0),
    }
    report.nulled = {
        "delta columns on PID change (§9)": n_pid,
        "delta columns on session start (§5.4)": n_session,
        **{f"isolated zero {col} (§5.5)": n for col, n in n_sanitize.items() if n},
    }
    report.rows_out = len(kept)
    return kept, rejected, report


def join(system: pd.DataFrame, process: pd.DataFrame,
         interval: float = INTERVAL) -> pd.DataFrame:
    """Inner-join system and process rows on (gateway_id, timestamp).

    v1.5 puts both gateways on the same wall-clock grid, so an exact join works
    with no resampling. A timestamp present in one file but not the other is
    treated as missing and never interpolated (brief §5.6, §2.2).
    """
    if system.empty or process.empty:
        return pd.DataFrame()
    left = process.assign(t_grid=snap_to_grid(process["timestamp"], interval))
    right = system.assign(t_grid=snap_to_grid(system["timestamp"], interval))
    keys = ["gateway_id", "t_grid"]
    sys_cols = keys + [c for c in right.columns
                       if c not in left.columns and c not in keys]
    return left.merge(right[sys_cols], on=keys, how="inner", suffixes=("", "_sys"))
