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
