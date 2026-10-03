"""Data-integrity checks — the §2.1 fingerprints and coverage checks.

These are *reported, never cleaned away*. In v1.5 data every fingerprint below
indicates a real fault worth investigating; in pre-v1.5 data it indicates the
affected columns are void and the KPIs derived from them are meaningless.

Checks run on the raw (pre-clean) frame, because cleaning would remove some of
the very rows that carry the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .constants import GRID_TOLERANCE_S, INTERVAL, P_MODEL_IDLE_MW

FROZEN_RSS_KB = 592     # the wrapper-shell RSS fingerprint (brief §2.1)
FLATLINE_MIN_ROWS = 120  # ~1 hour at 30 s before calling a flatline a fault


@dataclass
class Finding:
    severity: str        # "error" | "warning" | "info"
    gateway_id: str
    check: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.severity.upper():7}] {self.gateway_id}: {self.check} — {self.detail}"


def _findings_frame(findings: list[Finding]) -> pd.DataFrame:
    return pd.DataFrame([f.__dict__ for f in findings],
                        columns=["severity", "gateway_id", "check", "detail"])


def check_jiffie_overflow(system: pd.DataFrame) -> list[Finding]:
    """CPU/power/energy flat at their zero-CPU values from one row onward.

    Pre-v1.5 the /proc/stat totals crossed INT_MAX after ~62 days of uptime and
    mawk emitted them in scientific notation, collapsing the delta to 0. Every
    CPU, power and energy value after that point is void.
    """
    out: list[Finding] = []
    for gid, group in system.groupby("gateway_id", sort=False, dropna=False):
        group = group.sort_values("timestamp")
        dead = (group["cpu_all_pct"].fillna(0) == 0) & (
            group["cpu_power_est_mw"].fillna(P_MODEL_IDLE_MW) == P_MODEL_IDLE_MW
        )
        # Longest run of dead rows that reaches the end of the series.
        tail = dead.iloc[::-1].cummin().iloc[::-1]
        n = int(tail.sum())
        if n >= FLATLINE_MIN_ROWS:
            first = group.loc[tail, "timestamp"].min()
            out.append(Finding(
                "error", str(gid), "jiffie counter overflow (§2.1)",
                f"cpu_all_pct and cpu_power_est_mw flat at zero-CPU values for the "
                f"final {n} rows, from {first} onward; CPU, power and energy are void there",
            ))
    return out


def check_frozen_process(process: pd.DataFrame) -> list[Finding]:
    """Process rows frozen at the wrapper-shell fingerprint (brief §2.1)."""
    out: list[Finding] = []
    for gid, group in process.groupby("gateway_id", sort=False, dropna=False):
        frozen = (
            (group["threads"] == 1)
            & (group["mem_rss_kb"].between(FROZEN_RSS_KB - 50, FROZEN_RSS_KB + 50))
            & (group["cpu_pct"].fillna(0) == 0)
        )
        n = int(frozen.sum())
        if n >= FLATLINE_MIN_ROWS:
            out.append(Finding(
                "error", str(gid), "wrapper-shell PID selection (§2.1)",
                f"{n} rows with threads=1, mem_rss_kb~{FROZEN_RSS_KB}, cpu_pct=0 — "
                f"the collector was measuring the launching shell, not the workload",
            ))
    return out


def check_grid_drift(system: pd.DataFrame, aggregated: bool = False) -> list[Finding]:
    """Timestamps drifting off the wall-clock grid (pre-v1.5 sleep drift).

    With `aggregated`, the run re-grids the samples into buckets, so drift no
    longer costs rows; it is still reported, as information.
    """
    out: list[Finding] = []
    for gid, group in system.groupby("gateway_id", sort=False, dropna=False):
        from .clean import grid_offset
        off = grid_offset(group["timestamp"]).abs() > GRID_TOLERANCE_S
        share = off.mean() if len(group) else 0.0
        if share > 0.10:
            consequence = ("resolved by --granularity aggregation" if aggregated
                           else "cross-gateway timestamp joins will lose most rows")
            out.append(Finding(
                "info" if aggregated else "warning", str(gid), "sample grid drift (§2.1)",
                f"{share:.0%} of rows are more than {GRID_TOLERANCE_S:g}s off the "
                f":00/:30 grid — pre-v1.5 sleep drift; {consequence}",
            ))
    return out


def check_coverage(system: pd.DataFrame) -> list[Finding]:
    """Missing days and short days within each gateway's window (brief §2)."""
    out: list[Finding] = []
    expected_per_day = int(24 * 3600 / INTERVAL)
    for gid, group in system.groupby("gateway_id", sort=False, dropna=False):
        days = group["timestamp"].dt.normalize()
        counts = days.value_counts().sort_index()
        full_span = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        missing = full_span.difference(counts.index)
        if len(missing):
            shown = ", ".join(d.date().isoformat() for d in missing[:5])
            more = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
            out.append(Finding("warning", str(gid), "missing days",
                               f"no rows for {len(missing)} day(s): {shown}{more}"))
        thin = counts[(counts < 0.5 * expected_per_day) & (counts.index.isin(full_span[1:-1]))]
        if len(thin):
            out.append(Finding(
                "info", str(gid), "partial days",
                f"{len(thin)} interior day(s) below 50% of the expected "
                f"{expected_per_day} samples — collector was down part of the day",
            ))
    return out


def check_schema_mix(system: pd.DataFrame, process: pd.DataFrame) -> list[Finding]:
    """Warn when one gateway's window mixes collector generations."""
    out: list[Finding] = []
    for kind, df in (("system", system), ("process", process)):
        if df.empty or "schema_generation" not in df:
            continue
        for gid, group in df.groupby("gateway_id", sort=False, dropna=False):
            gens = sorted(set(group["schema_generation"].dropna()))
            if len(gens) > 1:
                out.append(Finding(
                    "warning", str(gid), f"mixed {kind} schema generations",
                    f"window spans {', '.join(gens)}; columns absent in the older "
                    f"generation are NaN there and their KPIs cover fewer samples",
                ))
            elif gens and gens[0] != "v1.5":
                out.append(Finding(
                    "info", str(gid), f"pre-v1.5 {kind} schema",
                    f"generation {gens[0]}: "
                    f"columns added later are NaN and their KPIs are unavailable",
                ))
    return out


def run_all(system: pd.DataFrame, process: pd.DataFrame,
            aggregated: bool = False) -> pd.DataFrame:
    """Run every check; returns a findings table (empty = clean)."""
    findings: list[Finding] = []
    if not system.empty:
        findings += check_jiffie_overflow(system)
        findings += check_grid_drift(system, aggregated)
        findings += check_coverage(system)
    if not process.empty:
        findings += check_frozen_process(process)
    findings += check_schema_mix(system, process)
    return _findings_frame(findings)
