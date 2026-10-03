"""Collector schema generations and the adapters that normalise them.

Three schema generations exist in `data/`:

    generation   system cols   process cols   collector      notes
    v1.0         21            13             pyemon 1.0-1.1 no gateway_id, no
                                                             disk/energy/gap_flag,
                                                             no ctxt/page-fault
    v1.2         26            14             pyemon 1.2     gateway_id added,
                                                             no gap_flag,
                                                             no ctxt/page-fault
    v1.5         27            22             pyemon 1.3-1.5 current; §3/§4 of
                                                             the brief

Everything is adapted up to the v1.5 column set. Columns a generation never
recorded are filled with NaN rather than zero, so KPIs that depend on them
degrade to NaN instead of silently reporting a fabricated 0.

Note that the v1.3, v1.4 and v1.5 collectors share one header, so the header
cannot tell them apart. The brief (§2.1) distinguishes them by *behavioural*
fingerprints instead; those live in `validate.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

SYSTEM_V15 = [
    "timestamp", "gateway_id", "cpu_all_pct",
    "cpu0_pct", "cpu1_pct", "cpu2_pct", "cpu3_pct",
    "mem_total_kb", "mem_used_kb", "mem_free_kb", "mem_available_kb",
    "mem_buffers_kb", "mem_cached_kb", "mem_used_pct",
    "swap_total_kb", "swap_used_kb",
    "temp_celsius", "volt_alarm", "cpu_power_est_mw",
    "load_1m", "load_5m", "load_15m", "disk_free_kb",
    "energy_est_delta_wh", "energy_est_cumul_wh", "energy_est_avg_wh",
    "gap_flag",
]
SYSTEM_V12 = [c for c in SYSTEM_V15 if c != "gap_flag"]
SYSTEM_V10 = [c for c in SYSTEM_V12 if c not in (
    "gateway_id", "disk_free_kb",
    "energy_est_delta_wh", "energy_est_cumul_wh", "energy_est_avg_wh",
)]

PROCESS_V15 = [
    "timestamp", "gateway_id", "pid", "state", "cpu_pct",
    "mem_rss_kb", "mem_vsz_kb", "mem_swap_kb", "mem_used_pct", "threads",
    "io_read_total_bytes", "io_write_total_bytes",
    "io_read_delta_bytes", "io_write_delta_bytes",
    "ctxt_vol_total", "ctxt_vol_delta",
    "ctxt_nonvol_total", "ctxt_nonvol_delta",
    "page_fault_min_total", "page_fault_min_delta",
    "page_fault_maj_total", "page_fault_maj_delta",
]
PROCESS_V12 = PROCESS_V15[:14]
PROCESS_V10 = [c for c in PROCESS_V12 if c != "gateway_id"]

# Columns that must be numeric after adaptation (everything but these).
NON_NUMERIC = {"timestamp", "gateway_id", "state"}

# Delta columns: reset to 0 by the collector on PID change, ambiguous with a
# real zero, and unreliable on the first sample of a session (brief §5.4, §9).
DELTA_COLUMNS = [
    "io_read_delta_bytes", "io_write_delta_bytes",
    "ctxt_vol_delta", "ctxt_nonvol_delta",
    "page_fault_min_delta", "page_fault_maj_delta",
]


@dataclass(frozen=True)
class SchemaGeneration:
    """One recognised on-disk header."""

    name: str
    kind: str               # "system" | "process"
    columns: list[str]
    collector_versions: str
    has_gateway_id: bool


GENERATIONS: list[SchemaGeneration] = [
    SchemaGeneration("v1.0", "system", SYSTEM_V10, "1.0-1.1", False),
    SchemaGeneration("v1.2", "system", SYSTEM_V12, "1.2", True),
    SchemaGeneration("v1.5", "system", SYSTEM_V15, "1.3-1.5", True),
    SchemaGeneration("v1.0", "process", PROCESS_V10, "1.0-1.1", False),
    SchemaGeneration("v1.2", "process", PROCESS_V12, "1.2", True),
    SchemaGeneration("v1.5", "process", PROCESS_V15, "1.3-1.5", True),
]

CANONICAL = {"system": SYSTEM_V15, "process": PROCESS_V15}


class UnknownSchemaError(ValueError):
    """Header matches no known collector generation."""


def identify(header: list[str], kind: str) -> SchemaGeneration:
    """Map a CSV header to its schema generation.

    Matching is on the exact column list, not the column count, so a truncated
    or reordered header is rejected rather than silently mis-parsed.
    """
    cleaned = [c.strip() for c in header]
    for gen in GENERATIONS:
        if gen.kind == kind and gen.columns == cleaned:
            return gen
    raise UnknownSchemaError(
        f"unrecognised {kind} header with {len(cleaned)} columns: "
        f"{','.join(cleaned[:6])}..."
    )


def missing_columns(gen: SchemaGeneration) -> list[str]:
    """Canonical columns this generation never recorded."""
    return [c for c in CANONICAL[gen.kind] if c not in gen.columns]
