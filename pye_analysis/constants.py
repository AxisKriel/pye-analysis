"""Measurement constants (brief §10) and pipeline defaults."""

from __future__ import annotations

# --- collector constants (brief §10) -------------------------------------
INTERVAL = 30.0          # s, sampling interval
HZ = 100                 # kernel timer frequency on the CM4
T_BASELINE_C = 37.3      # gateway idle temperature baseline, April 2026
P_MODEL_IDLE_MW = 2000   # CM4 idle power (empirical)
P_MODEL_SCALE_MW = 3000  # additional power at 100% CPU
PAGE_SIZE = 4096
GAP_THRESHOLD_S = 2 * INTERVAL   # gap_flag = 1 above this sample spacing
# The collector aims at the next INTERVAL boundary and deliberately overshoots by
# ~200 ms, so a stamp lands on :30 or :31 depending on where the second ticked.
# Anything within this tolerance of a boundary is on the grid; treating :31 as
# off-grid would discard about a fifth of healthy v1.5 data and break the
# cross-gateway join the brief relies on (§2.2).
GRID_TOLERANCE_S = 2.0
NUM_CPUS = 4
# Expected VSZ/RSS footprint per runtime (brief §6, KPI-8), lower and upper bound.
EXPECTED_VSZ_RSS = {"cpython": (11.0, 12.0), "nuitka": (7.0, 9.0)}
# Expected GIL pressure index per runtime (brief §6, KPI-11): CPython >> 3,
# Nuitka 1-2. None means unbounded.
EXPECTED_GPI = {"cpython": (3.0, None), "nuitka": (1.0, 2.0)}

# --- cleaning defaults (brief §9) ----------------------------------------
CPU_SPIKE_PCT = 15.0     # drop rows above this; jiffie-delta inflation artifact

# --- plotting defaults ----------------------------------------------------
# Blue = subject A / CPython, orange = subject B / Nuitka (brief §8.1).
SUBJECT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
DEFAULT_RESAMPLE = "10min"   # time-series downsampling; 30 s raw is unreadable
                             # over a 30-day window
