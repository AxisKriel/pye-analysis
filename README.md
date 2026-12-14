# pye-analysis

CLI-driven ETL, KPI and plotting pipeline for the CSVs produced by the pyemon
collector ([pyemon](https://github.com/AxisKriel/pye-monitor)). Every cleaning rule
and KPI formula comes from [`pye_agent_brief.md`](pye_agent_brief.md) at the repo
root and cites its section; the brief also documents the CSV schema.

Put the CSVs pulled off each gateway under `data/<dataset>/` (one directory per
gateway and pull, e.g. `data/gw-00000001_20260913/`), or point `--data` elsewhere.
`data/` is git-ignored.

The pipeline discovers the CSVs, adapts three collector schema generations up to
one canonical column set, reports integrity faults, cleans the data with a
ledger of what each rule cost, computes the KPIs, renders the figures, and emits
an HTML report plus a **runnable notebook** whose cells call the same functions
the CLI just called.

## Install

```bash
conda env create -f environment.yml
conda activate pye-analysis
pip install -e .
```

Python 3.13, pandas, numpy, matplotlib, fire, nbformat. `environment.yml` pins
the channel (conda-forge) and installs this package in editable mode.

## Use

```bash
# What is on disk, and which collector generation wrote it
pye-analysis datasets
pye-analysis datasets --detail

# Integrity checks only — nothing is cleaned, nothing is written
pye-analysis validate --dataset 12345673005_20260913

# The cleaning ledger for a window
pye-analysis clean --start 2026-09-01 --end 2026-09-13

# KPI table
pye-analysis kpis --start 2026-09-01 --end 2026-09-13
pye-analysis kpis --detail           # per gateway, with sample counts

# Figures only
pye-analysis plot --panel process_cpu,process_rss --formats png,pdf

# Everything: ETL, KPIs, figures, CSV/Parquet, HTML report, notebook
pye-analysis report --start 2026-09-01 --end 2026-09-13 --out out
pye-analysis report --execute        # also run the notebook and store its outputs

# Notebook alone
pye-analysis notebook --out out/sept --execute
```

Output lands in `out/<timestamp>/`: `index.html`, the figures, the cleaned
frames as CSV/Parquet and `analysis.ipynb`. The directory is the deliverable and
moves as a unit.

### Shared options

| Option | Meaning |
|---|---|
| `--data PATH` | data root (default: the repo's `data/`) |
| `--dataset NAME` | restrict to one dataset directory |
| `--start` / `--end` | inclusive window; a bare `--end` date covers that whole day |
| `--subject N2,P` | restrict the run to these subjects from subjects.yaml (matched by label, label without "Subject ", or serial); other datasets are skipped and never prompted for |
| `--subject "GW=Label (Runtime)"` | subject mapping override; comma-separate pairs. Also restricts the run to those gateways |
| `--config PATH` | subjects.yaml location |
| `--cpu-threshold N` | CPU spike filter, default 15 % (brief §9) |
| `--granularity W` | aggregate samples into `W`-wide wall-clock buckets (`1m`, `5min`, `1h`, or seconds) before cleaning; unset = raw samples. Gauges are averaged; deltas are summed and scaled to a complete bucket, so rates stay correct when a bucket is missing a sample |
| `--out PATH` | output root, default `out/` |
| `--yes` | never prompt: an unmapped gateway becomes an error |
| `--include-archived` | also scan `old/` and `*-test` datasets |

Fire puts shared options **before** the command, command options after:
`pye-analysis --start 2026-09-01 report --formats png`.

## Subjects

Gateways report only their serial, so the CPython/Nuitka assignment is external
knowledge held in `config/subjects.yaml` (git-ignored, since it holds device
identifiers). Start from the example:

```bash
cp config/subjects.yaml.example config/subjects.yaml
```

```yaml
subjects:
  "00000001":
    label: "Subject A"
    runtime: "CPython"
```

Resolution order: `--subject` override, then the config, then an interactive
prompt on a TTY, then a hard error. It is never inferred from the data — that
would infer the runtime from the very quantities under measurement (brief §11).
A gateway that spells its id differently across datasets (bare serial in one
pull, `hostname-serial` in another) is matched on the serial and collapsed into
one series before cleaning, so its system and process rows still join.

## Schema generations

Three headers exist in `data/`, all adapted up to the v1.5 column set. Columns a
generation never recorded become **NaN, never 0**, so their KPIs report as
unavailable rather than fabricated.

| Generation | system | process | Missing relative to v1.5 |
|---|---|---|---|
| v1.0 (pyemon 1.0-1.1) | 21 | 13 | `gateway_id`, disk, energy, `gap_flag`, context switches, page faults |
| v1.2 | 26 | 14 | `gap_flag`, context switches, page faults |
| v1.5 (pyemon 1.3-1.5) | 27 | 22 | — |

v1.3, v1.4 and v1.5 share a header, so they are told apart by the behavioural
fingerprints in `validate.py` (brief §2.1), not by column count.

## Layout

| Module | Stage |
|---|---|
| `discover.py` | find CSVs, resolve each file's schema generation |
| `load.py` | strip NULs, parse, adapt schemas, type-cast, de-duplicate |
| `validate.py` | §2.1 fingerprints and coverage — reported, never cleaned away |
| `clean.py` | flag/drop gap, spike and restart rows; null ambiguous deltas |
| `kpi.py` | KPI registry (§6) and supplementary metrics (§7) |
| `plots.py` | matplotlib figures (§8) |
| `report.py` | HTML report |
| `notebook.py` | per-run notebook generation and execution |
| `pipeline.py` | orchestration shared by CLI, report and notebook |
| `cli.py` | fire entry point |

## Notes on the data

- **Timestamps jitter by a second.** pyemon aims at the next 30 s boundary and
  overshoots by ~200 ms, so stamps land on `:30` or `:31`. The pipeline allows a
  2 s grid tolerance and joins on a snapped key; matching the raw string would
  discard about a fifth of healthy v1.5 data.
- **Cleaning is a ledger, not a filter.** Each rule flags rows with a reason;
  the report prints how many rows each rule cost and the rejected rows stay
  available for inspection (`result.rejected_system` / `.rejected_process`).
- **Integrity findings are reported, never repaired.** In v1.5 data every §2.1
  fingerprint means a real fault.

## License

MIT, see [LICENSE](LICENSE).
