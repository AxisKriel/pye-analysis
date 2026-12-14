# PYE Telemetry Analysis Brief
## Reference document for data-processing agents

This document provides everything needed to load, clean, compute, and compare
telemetry collected by the **pyemon v1.5** monitoring script running on two
Elastel EG410 IoT gateways (Raspberry Pi Compute Module 4, Debian Bullseye 11).

Only v1.5 data is in scope. Earlier collector versions (v1.0–v1.4) produced
files with a different schema and several known data-integrity defects; those
files are out of scope and should not be mixed into an analysis run. See §2.1
for how to recognise pre-v1.5 output if it turns up in a dataset.

---

## 1. Experiment Context

| | Subject A | Subject B |
|---|---|---|
| **Runtime** | CPython 3 (`python3 /firmware/app/run.py`) | Nuitka standalone binary (same source, compiled to native code, zero Python dependencies) |
| **Hardware** | EG410 gateway, CM4 (aarch64, 4× Cortex-A72, 4 GB RAM) | Identical hardware |
| **Collection** | pyemon v1.5 (see §2) | pyemon v1.5 (see §2) |
| **Duration** | ~30-day parallel run | Same |
| **Goal** | Quantify the runtime overhead of CPython relative to a compiled Nuitka binary running the same application workload |

**The two subjects run simultaneously on two different gateways.**
All comparisons are A vs B over the same calendar window.

---

## 2. Data Files

### Naming convention
```
system_YYYYMMDD.csv    — one file per day, system-wide metrics
process_YYYYMMDD.csv   — one file per day, per-process metrics
```

A file is rotated mid-day when it reaches `MAX_LINES` (17280 rows ≈ 6 days at
30 s, so in practice only after a same-day restart burst). The rotated file gets
an `_HHMMSS` suffix before `.csv`. Concatenate splits in chronological order
before analysis, de-duplicating by timestamp.

### Retention on the device
pyemon deletes `*.csv` older than `KEEP_DAYS` from `LOG_DIR` once a day.
`pyemon.service` sets `KEEP_DAYS=60` (the script's own default is 14, and a
systemd drop-in may override either), so a 30-day run normally survives intact —
but confirm the deployed value per gateway before trusting the window. Check for
missing dates at the start of the window before concluding a gateway was down.

### Schema — single version
All in-scope files use the v1.5 schema: **system = 27 columns, process = 22
columns**, both including `gateway_id`. The schema is unchanged since v1.3; the
v1.4 and v1.5 releases were correctness fixes to the collector, not column
changes.

Validate on load: the system header must contain `gap_flag` and the process
header must contain `ctxt_vol_total`. If either is missing, the file predates
v1.3 and is out of scope — reject it rather than back-filling columns.

### 2.1 Recognising out-of-scope (pre-v1.5) files

Schema alone does not distinguish v1.3/v1.4 from v1.5, so use these fingerprints.
Each is a defect fixed in v1.5; **none of them should appear in valid v1.5 data**,
and if one does it is a real anomaly worth reporting rather than cleaning away.

| Fingerprint | Meaning |
|---|---|
| `cpu_all_pct`, all `cpuN_pct`, `cpu_power_est_mw = 2000` and `energy_est_delta_wh` all flat at their zero-CPU values from one row onward, never recovering | Pre-v1.5 jiffie-counter overflow: `/proc/stat` totals crossed INT_MAX (~62 days uptime) and mawk emitted them in scientific notation, collapsing the delta to 0. All CPU, power and energy columns after that point are void. |
| Process rows frozen: `threads = 1`, `mem_rss_kb ≈ 592`, `cpu_pct = 0`, all totals static | Pre-v1.5 PID selection matched the wrapper shell (`/bin/sh -c …run.py`) instead of the workload. The whole process CSV is meaningless. |
| Collection stops dead mid-day with no further rows | Pre-v1.5 fatal arithmetic error from a counter in scientific notation (`syntax error: invalid arithmetic operator`) killed the collector. |
| Timestamps drifting off the 30 s grid, ~1 s per 4 samples | Pre-v1.5 `sleep INTERVAL` drift. v1.5 aligns to the wall clock. |

### 2.2 v1.5 timestamp grid

v1.5 sleeps to the next `INTERVAL` boundary on the wall clock, so samples land on
`:00` and `:30` of each minute and **both gateways share the same sample grid**.
Subject A and Subject B rows can therefore be joined on `timestamp` directly, with
no resampling or nearest-neighbour matching. Treat a timestamp that is not on the
grid as a gap-recovery or restart artifact.

---

## 3. System CSV Schema (27 columns, v1.5)

`INTERVAL` = 30 seconds between samples.

| # | Column | Type | Unit | Description |
|---|--------|------|------|-------------|
| 1 | `timestamp` | string | ISO 8601 | Sample wall-clock time (`YYYY-MM-DDTHH:MM:SS`) |
| 2 | `gateway_id` | string | — | Hostname/serial of the gateway |
| 3 | `cpu_all_pct` | float | % | All-core aggregate CPU utilisation (delta jiffie method) |
| 4 | `cpu0_pct` | float | % | Core 0 utilisation |
| 5 | `cpu1_pct` | float | % | Core 1 utilisation |
| 6 | `cpu2_pct` | float | % | Core 2 utilisation |
| 7 | `cpu3_pct` | float | % | Core 3 utilisation |
| 8 | `mem_total_kb` | int | kB | Total physical RAM |
| 9 | `mem_used_kb` | int | kB | Used RAM (total − free − buffers − cached) |
| 10 | `mem_free_kb` | int | kB | Free RAM |
| 11 | `mem_available_kb` | int | kB | Available RAM (kernel estimate for new allocations) |
| 12 | `mem_buffers_kb` | int | kB | Kernel buffer cache |
| 13 | `mem_cached_kb` | int | kB | Page cache |
| 14 | `mem_used_pct` | float | % | `mem_used_kb / mem_total_kb × 100` |
| 15 | `swap_total_kb` | int | kB | Total swap space |
| 16 | `swap_used_kb` | int | kB | Swap currently in use |
| 17 | `temp_celsius` | float | °C | CPU package temperature (`/sys/class/hwmon/hwmon0/temp1_input`) |
| 18 | `volt_alarm` | int | 0/1 | Under-voltage alarm (1 = alarm active) |
| 19 | `cpu_power_est_mw` | int | mW | **Model-based** power estimate: `P = 2000 + (cpu_all_pct/100) × 3000` |
| 20 | `load_1m` | float | — | 1-minute load average |
| 21 | `load_5m` | float | — | 5-minute load average |
| 22 | `load_15m` | float | — | 15-minute load average |
| 23 | `disk_free_kb` | int | kB | Free space on the partition hosting the log directory |
| 24 | `energy_est_delta_wh` | float | Wh | Energy consumed this sample: `(P_mW/1000) × (30/3600)` |
| 25 | `energy_est_cumul_wh` | float | Wh | Cumulative energy since last pyemon start (resets on restart) |
| 26 | `energy_est_avg_wh` | float | Wh | Running mean of `energy_est_delta_wh` since last pyemon start |
| 27 | `gap_flag` | int | 0/1 | 1 = first sample after a sampling gap > 60 s; CPU jiffie delta is unreliable for this row |

---

## 4. Process CSV Schema (22 columns, v1.5)

Tracks the single monitored process (Subject A: `python3 /firmware/app/run.py`;
Subject B: the Nuitka binary). If the process is not running, no row is written —
a missing process row for a timestamp that has a system row means the workload was
down (or restarting) at that moment, not that collection failed.

v1.5 resolves `PROCESS_MATCH` to the workload by excluding wrapper processes by
`comm` (`sh`, `bash`, `cron`, `sudo`, …) and taking the highest surviving PID, so
the rows describe the workload rather than the shell that launched it.

| # | Column | Type | Unit | Description |
|---|--------|------|------|-------------|
| 1 | `timestamp` | string | ISO 8601 | Matches system CSV timestamp |
| 2 | `gateway_id` | string | — | Same as system CSV |
| 3 | `pid` | int | — | Process ID (changes on restart; delta counters reset when PID changes) |
| 4 | `state` | string | — | `/proc/[pid]/stat` field 3 (R=running, S=sleeping, D=disk wait, Z=zombie) |
| 5 | `cpu_pct` | float | % | Process CPU: `(utime+stime delta) / HZ / INTERVAL × 100` (HZ=100) |
| 6 | `mem_rss_kb` | int | kB | Resident set size (`VmRSS` from `/proc/[pid]/status`) |
| 7 | `mem_vsz_kb` | int | kB | Virtual memory size (`VmSize`) |
| 8 | `mem_swap_kb` | int | kB | Swap used by process (`VmSwap`) |
| 9 | `mem_used_pct` | float | % | `mem_rss_kb / mem_total_kb × 100` |
| 10 | `threads` | int | — | Thread count (`Threads` from `/proc/[pid]/status`) |
| 11 | `io_read_total_bytes` | int | B | Cumulative bytes read since process start (`/proc/[pid]/io: read_bytes`) |
| 12 | `io_write_total_bytes` | int | B | Cumulative bytes written since process start |
| 13 | `io_read_delta_bytes` | int | B | Read bytes this interval (delta from previous sample; 0 on PID change) |
| 14 | `io_write_delta_bytes` | int | B | Write bytes this interval (delta from previous sample) |
| 15 | `ctxt_vol_total` | int | — | Voluntary context switches since process start (`/proc/[pid]/status`) |
| 16 | `ctxt_vol_delta` | int | — | Voluntary context switches this interval |
| 17 | `ctxt_nonvol_total` | int | — | Nonvoluntary context switches since process start |
| 18 | `ctxt_nonvol_delta` | int | — | Nonvoluntary context switches this interval |
| 19 | `page_fault_min_total` | int | — | Minor page faults since process start (`/proc/[pid]/stat` field 10) |
| 20 | `page_fault_min_delta` | int | — | Minor page faults this interval |
| 21 | `page_fault_maj_total` | int | — | Major page faults since process start (`/proc/[pid]/stat` field 12) |
| 22 | `page_fault_maj_delta` | int | — | Major page faults this interval |

---

## 5. Data Loading and Cleaning

Apply the following steps before any computation.

```
1. Read file as binary; strip all NUL bytes (\x00) before decoding as UTF-8.
   (NUL clusters can appear at file boundaries from partial writes during restart.)

2. Parse with standard CSV reader using the first row as header.

3. Drop system rows where gap_flag == 1.
   Reason: the CPU jiffie delta on the first sample after a gap covers more than
   one interval, producing an artificially inflated cpu_all_pct.
   The process CSV has no gap_flag: drop the process row whose timestamp matches
   a dropped system row, since its cpu_pct is inflated by the same mechanism.

4. Detect and discard energy session boundaries:
   Any row where energy_est_cumul_wh < previous row's energy_est_cumul_wh
   indicates a pyemon restart. The delta columns (io_*_delta, ctxt_*_delta,
   page_fault_*_delta) are also zeroed at restart boundaries — treat the first
   sample of each new session's delta columns as unreliable.

   A restart also breaks the wall-clock sample grid for one row: the first
   timestamp of a session is wherever the service happened to start, and only the
   following rows are back on :00/:30.

5. Cast numeric columns to float/int as appropriate.
   Use 0 as the default for missing or empty values.

   v1.5 sanitizes any unparseable /proc read by falling back to the previous
   sample's total, which yields a delta of exactly 0 for that row rather than a
   dead collector. An isolated zero delta between two nonzero ones is therefore
   possibly a sanitize fallback, not real idleness — but only when every counter
   from the same /proc read is zero too (io read+write; vol+nonvol switches;
   minor+major faults and process CPU from /proc/<pid>/stat). If any of them
   moved, the read succeeded and the zero is real: keep it. Exclude only true
   fallbacks from rate means. A fallback loses nothing — the held total puts
   the missed increment into the next delta — so window rates are unbiased.

6. Align system and process CSVs by timestamp for combined metrics.
   Under v1.5 both subjects share the wall-clock grid, so an exact timestamp join
   works across files and across gateways. If a timestamp appears in one but not
   the other, treat as missing — do not interpolate.
```

---

## 6. KPI Definitions and Formulas

All formulas operate over the **cleaned** dataset for a given comparison window
(e.g., one day, one week, or the full 30-day run).

`mean(x)` = arithmetic mean; `std(x)` = sample standard deviation;
`slope(y, x)` = linear regression slope; `n` = number of valid samples.

---

### KPI-2 — Process CPU Utilisation
```
value = mean(cpu_pct)                  [source: process CSV]
unit  = %
```
Direct indicator of interpreter overhead. CPython should be higher than Nuitka
for the same application workload.

---

### KPI-3 — Process Resident Memory (RSS)
```
value = mean(mem_rss_kb)               [source: process CSV]
unit  = kB
```
Physical RAM actively used by the process. Note: Nuitka standalone bundles its
own runtime, so its RSS may be higher than CPython despite lower CPU load.

---

### KPI-4 — I/O Write Rate
```
value = mean(io_write_delta_bytes) / INTERVAL    [source: process CSV]
unit  = B/s
(use only non-zero samples if the application writes in bursts)
```
Should be approximately equal between subjects if both execute the same workload.
A significant divergence indicates a code path difference between the builds.

---

### KPI-5 — Estimated Energy per Sample
```
value = mean(energy_est_delta_wh)      [source: system CSV]
unit  = Wh/sample
```
Model-based. Valid for cross-subject comparison because the same model
`P(mW) = 2000 + (cpu_all_pct/100) × 3000` is used for both gateways.

---

### KPI-6 — CPU Variability (CoV)
```
value = std(cpu_pct) / mean(cpu_pct)   [source: process CSV]
unit  = dimensionless
```
Measures execution determinism. CPython's GC cycles and GIL-induced pauses
create irregular CPU demand; Nuitka's compiled execution is more uniform.
Lower is more deterministic.

---

### KPI-7 — System Overhead Ratio
```
value = 4 × mean(cpu_all_pct) / mean(cpu_pct)    [source: system + process CSV]
        (filter: cpu_pct > 0.1 to avoid division noise)
unit  = × (multiplier)
```
Measures how much total system CPU is consumed per unit of process CPU.
`cpu_all_pct` is a percentage of all 4 cores and `cpu_pct` of one core, so the
factor 4 (NUM_CPUS) puts both in core-percent. A value of 1 means the monitored
process is the entire system load.
**Caution:** this ratio captures all background processes, not just the monitored
runtime's overhead. Only meaningful in a controlled environment where background
activity is stable across both subjects and collection periods.

---

### KPI-8 — VSZ / RSS Ratio
```
value = mean(mem_vsz_kb / mem_rss_kb)  [source: process CSV]
        (per-row division, then mean)
unit  = × (multiplier)
```
Ratio of virtual to physical memory footprint. CPython maps a large address space
(shared libs, interpreter arenas, module files) → high ratio (~11–12×). Nuitka
standalone has fewer memory-mapped regions → lower ratio (~7–9×).

---

### KPI-9 — RSS Growth Rate
```
value = slope(mem_rss_kb, elapsed_hours)    [source: process CSV]
unit  = kB/hour
```
Compute as linear regression slope of mem_rss_kb over time (x = hours since
first sample). Values near 0 indicate stable memory. Sustained positive slope
indicates a memory leak. Compute on a rolling 24-hour window for time-series
monitoring; over the full 30-day run for a summary figure.

---

### KPI-10 — Voluntary Context Switch Rate
```
value = mean(ctxt_vol_delta) / INTERVAL    [source: process CSV]
unit  = switches/second
```
Rate at which the process voluntarily yields the CPU. CPython's GIL forces a
voluntary yield approximately every 5 ms (configurable via sys.getswitchinterval).
Nuitka eliminates the bytecode dispatch loop, reducing GIL-driven yields.
Expected: CPython significantly higher than Nuitka.

---

### KPI-11 — GIL Pressure Index
```
value = mean(ctxt_vol_delta) / max(mean(ctxt_nonvol_delta), 1)
unit  = dimensionless
```
Ratio of voluntary to nonvoluntary context switches. A high value is the
statistical fingerprint of GIL-driven scheduling: the process yields by choice
(GIL release) far more often than it is forcibly preempted by the scheduler.
CPython: expected GPI >> 3. Nuitka: expected GPI closer to 1–2.

---

### KPI-12 — Minor Page Fault Rate
```
value = mean(page_fault_min_delta) / INTERVAL    [source: process CSV]
unit  = faults/second
```
Rate of minor page faults (page already in RAM but not yet mapped into the
process). CPython generates these continuously via its arena allocator and
bytecode-driven object creation. Nuitka's compiled code allocates less
dynamically. Expected: CPython higher.

Major page fault rate (`page_fault_maj_delta / INTERVAL`) should be near zero
for both subjects in steady state; any sustained nonzero value indicates
memory pressure causing disk reads.

---

### KPI-13 — CPU Cost per Write Byte
```
value = mean(cpu_pct × INTERVAL / io_write_delta_bytes)
        (filter: io_write_delta_bytes > 0 and cpu_pct < spike threshold)
unit  = %·s / B
```
Normalises CPU consumption by actual I/O output — a runtime efficiency ratio.
CPython burns more CPU per byte written due to interpreter overhead. Expected:
Nuitka lower (more efficient).

---

### KPI-14 — Write Regularity (CoV)
```
write_nz = io_write_delta_bytes values where io_write_delta_bytes > 0
value    = std(write_nz) / mean(write_nz)
unit     = dimensionless
```
Consistency of write burst size across samples. GC pauses in CPython displace
write calls relative to the 30-second sampling window, producing more variable
burst sizes. Expected: CPython CoV higher than Nuitka.

---

### KPI-15 — Thermal Delta
```
T_baseline = 37.3°C  (gateway idle baseline, measured April 2026)
value      = mean(temp_celsius) − T_baseline    [source: system CSV]
unit       = °C above baseline
```
Sustained thermal load above idle. Proportional to CPU load; should track KPI-2
closely. Expected: CPython warmer.

---

## 7. Supplementary Time-Series Metrics (for plotting)

These are not summary KPIs but useful as time-series panels.

| Metric | Formula / column | Notes |
|--------|-----------------|-------|
| Per-core CPU | `cpu0_pct … cpu3_pct` | Check for core imbalance between subjects |
| Core imbalance | `std([cpu0,cpu1,cpu2,cpu3])` per sample | High = uneven load distribution |
| Memory pressure index | `(mem_used_kb + swap_used_kb × 2) / mem_total_kb` | Penalises swap more heavily |
| Energy cost per write byte | `energy_est_delta_wh / (io_write_delta_bytes/1e6)` | Wh/MB written |
| Load average drift | `load_15m − load_1m` | Positive = load increasing; negative = declining |
| Swap pressure frequency | Fraction of samples with `swap_used_kb > 0` | Per day or per hour |
| Firmware share of system CPU | `cpu_pct / 4` | `cpu_pct` is % of one core, `cpu_all_pct` % of all 4; convert before comparing them |
| Background CPU | `cpu_all_pct − cpu_pct / 4` | System CPU not charged to the firmware PID; drives most cross-subject differences in KPI-5 and KPI-7 |

---

## 8. Recommended Plot Set

For each KPI and supplementary metric, produce:

1. **Time series** — both subjects overlaid on the same axes, one panel per metric.
   X axis: wall-clock time. Use a consistent colour: e.g. blue = CPython, orange = Nuitka.

2. **Daily summary bar chart** — mean ± 1 std per day for each subject side by side.

3. **Distribution histogram / violin** — one distribution per subject over the full window,
   for KPI-2 (CPU), KPI-3 (RSS), KPI-6 (CPU CoV), KPI-10 (vol ctxt switch rate).

4. **Scatter: process CPU vs system CPU** — one point per sample, colour by subject.
   Helps visualise KPI-7 (system overhead ratio) and background noise.

5. **Cumulative energy** — `energy_est_cumul_wh` over the full 30-day window per subject
   (reset sessions concatenated end-to-end rather than overlaid).

6. **KPI summary table** — final row: subject A value, subject B value, ratio A/B,
   and a directional flag (✓ if Nuitka is better as expected, ✗ if unexpected).

---

## 9. Spike and Anomaly Filtering

Before computing any statistic, apply:

```
# CPU spike filter (both system and process CSV)
drop rows where cpu_all_pct > 15   (system)
drop rows where cpu_pct > 15       (process)

These are measurement artifacts from the jiffie delta inflation at gap boundaries.
gap_flag == 1 already identifies these rows in the system CSV; the numeric
threshold catches the matching process rows, which carry no gap_flag.

# Energy session boundary
When energy_est_cumul_wh drops (restart detected), treat as a new session.
Do not compare cumulative energy across restarts; compare delta values instead.

# PID change
When pid changes between consecutive rows, set delta columns (io_*_delta,
ctxt_*_delta, page_fault_*_delta) to NaN / exclude from rate calculations
for that row. The script already zeros these on PID change, but a zero
io_write_delta when the previous total was nonzero is ambiguous; exclude it.

# Off-grid timestamp
Any row whose timestamp is not on the INTERVAL wall-clock boundary (:00 / :30)
is the first row of a new pyemon session. Treat its delta and CPU columns the
same as a gap row.

# Frozen / void data
If any §2.1 fingerprint appears — CPU and energy flat at zero from one row on,
or process rows frozen at ~592 kB RSS and 1 thread — stop and report it rather
than filtering. In v1.5 these indicate a real fault, not a known artifact.
```

---

## 10. Constants

| Constant | Value | Source |
|----------|-------|--------|
| `INTERVAL` | 30 s | Sampling interval |
| `HZ` | 100 | Kernel timer frequency (jiffies/s) on this platform |
| `T_baseline` | 37.3 °C | Gateway idle temperature, April 2026 low-load baseline |
| `P_model_idle` | 2000 mW | CM4 idle power (empirical) |
| `P_model_scale` | 3000 mW | Additional power at 100% CPU (empirical) |
| `PAGE_SIZE` | 4096 B | Memory page size on CM4 (aarch64) |
| `mem_total_kb` | ~3,900,000 kB | Physical RAM (read from data; use first non-zero value) |
| `MAX_LINES` | 17280 rows | Per-file row cap before `_HHMMSS` rotation |
| `KEEP_DAYS` | 60 days (unit); 14 (script default) | On-device CSV retention; older files are deleted |
| `GAP_THRESHOLD` | 60 s (2 × INTERVAL) | `gap_flag = 1` above this sample spacing |

---

## 11. Subject Identification

Both gateways report their serial number as `gateway_id`. Use this to split
a combined dataset into Subject A and Subject B:

- **Subject A (CPython):** gateway running `python3 /firmware/app/run.py`
- **Subject B (Nuitka):** gateway running the standalone compiled binary

The gateway_id values will be different strings; map them to A/B by querying
which process command line each gateway reports (check process CSV `state`
column is populated and `pid` is consistent with the expected binary).
If unknown at analysis time, treat each unique `gateway_id` as one subject
and label accordingly.

---

*Document version: 1.1 — updated 2026-09-13 for pyemon v1.5*
*Produced for the PYE project*
