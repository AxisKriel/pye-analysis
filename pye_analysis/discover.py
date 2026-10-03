"""Stage 1 — discover CSV files on disk and describe what they are.

A *dataset* is one directory of pyemon output pulled off a gateway, e.g.
`data/12345673005_20260913/`. Filenames follow `{kind}_{date}[_{HHMMSS}].csv`
where `date` is `YYYYMMDD` (current) or `YYYY-MM-DD` (pyemon 1.0). The optional
`_HHMMSS` suffix marks a file rotated mid-day at MAX_LINES (brief §2).
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import schema

# Directories skipped unless `include_archived=True`: superseded collections and
# short smoke-test pulls. They overlap the real windows and would otherwise be
# merged into them by the (gateway_id, timestamp) de-duplication.
ARCHIVED_DIR_NAMES = {"old", "archive"}
ARCHIVED_DIR_SUFFIXES = ("-test",)


def is_archived(path: Path) -> bool:
    name = path.name.lower()
    return name in ARCHIVED_DIR_NAMES or name.endswith(ARCHIVED_DIR_SUFFIXES)


FILENAME_RE = re.compile(
    r"^(?P<kind>system|process)_"
    r"(?P<date>\d{8}|\d{4}-\d{2}-\d{2})"
    r"(?:_(?P<rotation>\d{6}))?\.csv$"
)


@dataclass
class CsvFile:
    """One discovered CSV, with its schema generation resolved from the header."""

    path: Path
    kind: str
    date: dt.date
    rotation: str | None
    dataset: str
    generation: str | None = None
    columns: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def sort_key(self) -> tuple:
        return (self.date, self.rotation or "")


def parse_filename(path: Path, dataset: str) -> CsvFile | None:
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    raw = m["date"]
    date = dt.date.fromisoformat(raw if "-" in raw else f"{raw[:4]}-{raw[4:6]}-{raw[6:]}")
    return CsvFile(path=path, kind=m["kind"], date=date,
                   rotation=m["rotation"], dataset=dataset)


def _read_header(path: Path) -> list[str]:
    """Read the header line, tolerating the NUL bytes described in brief §5.1."""
    with path.open("rb") as fh:
        raw = fh.readline(1 << 16).replace(b"\x00", b"")
    return raw.decode("utf-8", errors="replace").strip().split(",")


def scan_dataset(root: Path) -> list[CsvFile]:
    """Discover and classify every pyemon CSV directly inside `root`."""
    root = Path(root)
    files: list[CsvFile] = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        entry = parse_filename(path, dataset=root.name)
        if entry is None:
            continue
        try:
            entry.columns = _read_header(path)
            entry.generation = schema.identify(entry.columns, entry.kind).name
        except (schema.UnknownSchemaError, OSError) as exc:
            entry.error = str(exc)
        files.append(entry)
    return sorted(files, key=lambda f: (f.kind, f.sort_key))


def scan_root(root: Path, recursive: bool = True,
              include_archived: bool = False) -> list[CsvFile]:
    """Discover datasets under `root`.

    `root` may be a single dataset directory or a parent holding many (the
    repo's `data/`, which also nests `old/` and `tracking/` subtrees). Archived
    and `-test` datasets are skipped by default — they overlap the real windows
    and would silently merge into them. `root` itself is always scanned, so
    pointing `--data` straight at an archived directory still works.
    """
    root = Path(root)
    found = scan_dataset(root)
    if recursive:
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            if not include_archived and is_archived(child):
                continue
            found.extend(scan_root(child, recursive=True,
                                   include_archived=include_archived))
    return found


def inventory(files: list[CsvFile]) -> pd.DataFrame:
    """Tabular summary of discovered files, one row per file."""
    return pd.DataFrame([
        {
            "dataset": f.dataset, "kind": f.kind, "date": f.date,
            "rotation": f.rotation, "generation": f.generation,
            "columns": len(f.columns), "path": str(f.path), "error": f.error,
        }
        for f in files
    ])


def summarise(files: list[CsvFile]) -> pd.DataFrame:
    """One row per (dataset, kind): date span, file count, schema generations."""
    inv = inventory(files)
    if inv.empty:
        return inv
    grouped = inv.groupby(["dataset", "kind"], dropna=False)
    return grouped.agg(
        files=("path", "count"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        generations=("generation", lambda s: ",".join(sorted(set(s.dropna())))),
        unreadable=("error", lambda s: int(s.notna().sum())),
    ).reset_index()


def select(
    files: list[CsvFile],
    kind: str | None = None,
    dataset: str | None = None,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> list[CsvFile]:
    """Filter discovered files by kind, dataset and *file date*.

    The date filter is deliberately inclusive at both ends and applied on the
    filename date, not on row timestamps — a file is loaded whole and the rows
    are trimmed later, because a rotated file can straddle the boundary.
    """
    out = files
    if kind:
        out = [f for f in out if f.kind == kind]
    if dataset:
        out = [f for f in out if f.dataset == dataset]
    if start:
        out = [f for f in out if f.date >= start]
    if end:
        out = [f for f in out if f.date <= end]
    return out
