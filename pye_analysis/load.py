"""Stage 2 — read CSVs into a canonical, typed DataFrame.

Loading is deliberately separate from cleaning: this module only turns bytes
into correctly typed, schema-normalised rows. Every judgement about which rows
are *trustworthy* lives in `clean.py`, so the raw frame stays inspectable.

Load order, per brief §5.1-§5.2 and §5.5:
    1. read as binary and strip NUL bytes (partial writes during restart),
    2. parse CSV with the first row as header,
    3. adapt the header's schema generation up to the v1.5 column set,
    4. cast numeric columns, leaving unparseable values as NaN,
    5. concatenate rotated splits in chronological order and de-duplicate.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import pandas as pd

from . import schema
from .constants import GAP_THRESHOLD_S, INTERVAL
from .discover import CsvFile


def read_bytes_stripped(path: Path) -> bytes:
    """Read a file with NUL bytes removed (brief §5.1)."""
    return Path(path).read_bytes().replace(b"\x00", b"")


def load_file(entry: CsvFile) -> pd.DataFrame:
    """Load one CSV into the canonical v1.5 column set for its kind.

    Columns the file's schema generation never recorded are added as NaN, never
    as 0 — a KPI over a column that was never collected must come out NaN.
    """
    gen = schema.identify(entry.columns, entry.kind)
    raw = read_bytes_stripped(entry.path)
    df = pd.read_csv(
        io.BytesIO(raw),
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        on_bad_lines="warn",
        encoding_errors="replace",
    )
    df.columns = [c.strip() for c in df.columns]

    for column in schema.missing_columns(gen):
        df[column] = pd.NA
    df = df[schema.CANONICAL[entry.kind]].copy()

    # Provenance: which file and which collector generation each row came from.
    df["schema_generation"] = gen.name
    df["source_file"] = entry.path.name
    df["dataset"] = entry.dataset

    # pyemon 1.0 wrote no gateway_id; fall back to the dataset directory name so
    # rows stay attributable and joinable.
    if not gen.has_gateway_id:
        df["gateway_id"] = entry.dataset

    return _cast(df, entry.kind)


def _cast(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Cast timestamp and numeric columns; unparseable values become NaN."""
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    for column in schema.CANONICAL[kind]:
        if column in schema.NON_NUMERIC:
            continue
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in ("gateway_id", "state"):
        if column in df:
            df[column] = df[column].astype("string")
    return df


def load_many(entries: list[CsvFile], kind: str) -> pd.DataFrame:
    """Load and concatenate every file of one kind.

    Rotated same-day splits are concatenated in chronological order and
    de-duplicated on (gateway_id, timestamp), keeping the first occurrence
    (brief §2). Rows with an unparseable timestamp are dropped here — they
    cannot be placed on the sample grid at all.
    """
    entries = [e for e in entries if e.kind == kind and e.error is None]
    if not entries:
        return pd.DataFrame(columns=schema.CANONICAL[kind])

    frames = []
    for entry in sorted(entries, key=lambda e: (e.dataset, e.sort_key)):
        try:
            frames.append(load_file(entry))
        except (schema.UnknownSchemaError, pd.errors.ParserError) as exc:
            warnings.warn(f"skipping {entry.path}: {exc}", stacklevel=2)

    df = pd.concat(frames, ignore_index=True)
    bad_ts = int(df["timestamp"].isna().sum())
    if bad_ts:
        warnings.warn(f"dropping {bad_ts} rows with unparseable timestamps", stacklevel=2)
        df = df[df["timestamp"].notna()]

    df = (df.sort_values(["gateway_id", "timestamp", "source_file"])
            .drop_duplicates(subset=["gateway_id", "timestamp"], keep="first")
            .reset_index(drop=True))
    return df


def trim_range(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Restrict rows to [start, end] on the `timestamp` column.

    Both bounds are inclusive and accept anything pandas can parse; a bare date
    as `end` is extended to the end of that day so `--end 2026-09-13` means the
    whole of the 13th.
    """
    if df.empty:
        return df
    out = df
    if start is not None:
        out = out[out["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        bound = pd.Timestamp(end)
        if bound.normalize() == bound:
            bound += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        out = out[out["timestamp"] <= bound]
    return out.reset_index(drop=True)


# --- optional time-bucket aggregation ---------------------------------------
#
# pyemon before v1.5 slept INTERVAL from "now" rather than to the next wall-clock
# boundary, so its stamps drift across the :00/:30 grid. Cleaning treats an
# off-grid row as a gap row and the system/process join matches on that grid, so
# drifting data loses most of its rows. Aggregating into fixed wall-clock buckets
# puts every gateway back on one shared grid; downstream stages then treat one
# bucket as one sample, with the bucket width as the sample interval.

# Per-sample increments: summed, so a bucket's delta covers the whole bucket.
_SUM_COLUMNS = {"energy_est_delta_wh"} | set(schema.DELTA_COLUMNS)
# Running totals, identity and provenance: the bucket's last sample wins.
_LAST_COLUMNS = {
    "energy_est_cumul_wh", "energy_est_avg_wh",
    "pid", "state",
    "io_read_total_bytes", "io_write_total_bytes",
    "ctxt_vol_total", "ctxt_nonvol_total",
    "page_fault_min_total", "page_fault_maj_total",
}
# Flags: set for the bucket if any sample in it set them.
_MAX_COLUMNS = {"gap_flag", "volt_alarm"}
# Everything else numeric (percentages, gauges, load averages) is averaged.


def parse_granularity(value) -> pd.Timedelta | None:
    """Parse `--granularity`: `1m`, `5min`, `1h`, or a bare number of seconds.

    None or an empty string means no aggregation.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        width = pd.Timedelta(seconds=float(value))
    else:
        text = str(value).strip()
        width = pd.Timedelta(seconds=float(text)) if text.replace(".", "", 1).isdigit() \
            else pd.Timedelta(text)
    if width < pd.Timedelta(seconds=INTERVAL):
        # Narrower buckets than the sample interval leave every other bucket
        # empty, and the gap rules would then flag every row.
        raise ValueError(f"granularity {value!r} is shorter than the {INTERVAL:g}s "
                         f"sampling interval")
    return width


def aggregate(df: pd.DataFrame, kind: str, width: pd.Timedelta) -> pd.DataFrame:
    """Collapse samples into wall-clock buckets of `width`, per gateway.

    Each bucket is stamped with its start. Deltas and energy increments are
    summed and scaled to a complete bucket (sum × expected / valid samples), so
    a per-second rate is sum / width whatever the bucket's sample count. Running totals and identity columns take the bucket's last sample,
    flags take the maximum, and every other numeric column is averaged.

    Two columns are added. `bucket_samples` counts the samples in the bucket.
    `bucket_gap` marks a bucket holding a sample that followed a raw spacing
    above GAP_THRESHOLD_S: that sample's jiffie delta is inflated (brief §5.3),
    and once it is averaged with its neighbours the spike filter can no longer
    see it, so the gap has to be detected before the samples are merged.
    """
    if df.empty:
        out = df.copy()
        out["bucket_samples"] = pd.Series(dtype="int64")
        out["bucket_gap"] = pd.Series(dtype=bool)
        return out

    df = df.sort_values(["gateway_id", "timestamp"]).copy()
    spacing = df.groupby("gateway_id", sort=False, dropna=False)["timestamp"].diff()
    df["bucket_gap"] = (spacing.dt.total_seconds() > GAP_THRESHOLD_S).fillna(False)
    df["bucket_samples"] = 1
    df["timestamp"] = df["timestamp"].dt.floor(width)

    expected = width.total_seconds() / INTERVAL  # samples in a complete bucket
    numeric = set(schema.CANONICAL[kind]) - schema.NON_NUMERIC
    rules: dict[str, object] = {"bucket_gap": "max", "bucket_samples": "sum"}
    for column in df.columns:
        if column in ("gateway_id", "timestamp") or column in rules:
            continue
        if column in _SUM_COLUMNS:
            # Scaled to a full bucket, so a bucket missing a sample (or holding a
            # NaN delta) keeps its true rate instead of reading low by
            # valid/expected. An all-NaN bucket stays NaN.
            rules[column] = lambda s: (s.sum() * expected / s.count()
                                       if s.count() else float("nan"))
        elif column in _MAX_COLUMNS:
            rules[column] = "max"
        elif column in numeric and column not in _LAST_COLUMNS:
            rules[column] = "mean"
        else:
            rules[column] = "last"

    out = (df.groupby(["gateway_id", "timestamp"], sort=True, dropna=False)
             .agg(rules).reset_index())
    out["bucket_gap"] = out["bucket_gap"].astype(bool)
    return out[[c for c in df.columns if c in out.columns]]
