"""Subject identity — mapping a `gateway_id` to an experiment subject.

The brief (§11) says both gateways report only their serial, so the CPython vs
Nuitka assignment is external knowledge. It lives in `config/subjects.yaml`:

    subjects:
      "gw-12345673012":
        label: "Subject A"
        runtime: "CPython"
        notes: "python3 /firmware/app/run.py"

Resolution order for each gateway_id found in the data:
    1. an explicit `--subject GATEWAY=Label` passed on the command line,
    2. an entry in subjects.yaml (exact gateway_id, or its serial suffix),
    3. an interactive prompt, when attached to a TTY,
    4. otherwise a hard error naming the unmapped gateways — never a guess.

Step 4 matters: inferring the runtime from the data would infer it from the
very quantities under measurement (VSZ/RSS ratio, context-switch ratio), which
would make the conclusion circular.
"""

from __future__ import annotations

import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "subjects.yaml"
SERIAL_RE = re.compile(r"(\d{8,})")


class SubjectResolutionError(RuntimeError):
    """A gateway_id in the data has no subject mapping and none can be asked for."""


@dataclass
class Subject:
    gateway_id: str
    label: str
    runtime: str = ""
    notes: str = ""

    @property
    def display(self) -> str:
        return f"{self.label} ({self.runtime})" if self.runtime else self.label


def _serial(gateway_id: str) -> str | None:
    m = SERIAL_RE.search(str(gateway_id))
    return m.group(1) if m else None


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, dict]:
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return data.get("subjects", {}) or {}


def save_config(mapping: dict[str, dict], path: Path | str = DEFAULT_CONFIG) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Maps gateway_id (as written into the CSVs) to an experiment subject.\n"
        "# A key may also be the bare serial; it matches any gateway_id containing it.\n"
        "# Edit by hand, or let `pye-analysis subjects assign` write entries here.\n"
    )
    path.write_text(header + yaml.safe_dump({"subjects": mapping}, sort_keys=True))
    return path


def parse_overrides(subject: str | list[str] | dict | None) -> dict[str, str]:
    """Parse `--subject` into a mapping.

    Accepts one pair (`GATEWAY=Label`), several separated by commas, a list, or
    a dict. A comma-separated fragment without its own `=` is treated as part of
    the preceding label, so a label may itself contain a comma.
    """
    if not subject:
        return {}
    if isinstance(subject, dict):
        return {str(k): str(v) for k, v in subject.items()}

    items: list[str] = []
    for chunk in ([subject] if isinstance(subject, str) else list(subject)):
        for fragment in str(chunk).split(","):
            if "=" in fragment or not items:
                items.append(fragment)
            else:
                items[-1] += "," + fragment

    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--subject expects GATEWAY_ID=Label, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def parse_subject_arg(subject) -> tuple[dict[str, str], list[str]]:
    """Split `--subject` into (overrides, selectors).

    A fragment with `=` is an override (`GATEWAY=Label`), as in
    `parse_overrides`. A fragment without one names a subject already in
    subjects.yaml — `N2,P` selects "Subject N2" and "Subject P". A bare fragment
    right after an override still continues that override's label, so put
    selectors before overrides when mixing the two.
    """
    if not subject:
        return {}, []
    if isinstance(subject, dict):
        return {str(k): str(v) for k, v in subject.items()}, []

    overrides: list[str] = []
    selectors: list[str] = []
    last_was_override = False
    for chunk in ([subject] if isinstance(subject, str) else list(subject)):
        for fragment in str(chunk).split(","):
            if "=" in fragment:
                overrides.append(fragment)
                last_was_override = True
            elif last_was_override:
                overrides[-1] += "," + fragment
            elif fragment.strip():
                selectors.append(fragment.strip())
    return parse_overrides(overrides), selectors


def select_keys(selectors: list[str], overrides: dict[str, str],
                config_path: Path | str = DEFAULT_CONFIG) -> list[str] | None:
    """Gateway keys the run is restricted to, or None for no restriction.

    Each selector must match exactly one subjects.yaml entry, by its key or
    serial, its label, its label without a leading "Subject ", or its display
    name — so `N2` finds "Subject N2". Override keys are included as given.
    """
    if not selectors and not overrides:
        return None
    mapping = {str(k): v for k, v in load_config(config_path).items()}
    keys: list[str] = list(overrides)
    for selector in selectors:
        wanted = selector.casefold()
        hits = []
        for key, entry in mapping.items():
            label = str(entry.get("label", key))
            names = {key, label, label.removeprefix("Subject ").strip(),
                     Subject(key, label, entry.get("runtime", "")).display}
            if wanted in {n.casefold() for n in names} or _serial(selector) == _serial(key):
                hits.append(key)
        if len(hits) != 1:
            known = ", ".join(f"{k} ({v.get('label', k)})" for k, v in mapping.items())
            problem = "matches no subject" if not hits else f"is ambiguous ({', '.join(hits)})"
            raise SubjectResolutionError(
                f"--subject {selector!r} {problem} in {config_path}; known: {known}")
        keys.append(hits[0])
    return list(dict.fromkeys(keys))


def filter_files(files: list, keys: list[str] | None) -> list:
    """Drop datasets whose name carries a serial that no selected key matches.

    Datasets named without a serial are kept; their rows are filtered after
    loading by `filter_rows`.
    """
    if keys is None:
        return files
    return [f for f in files
            if _serial(f.dataset) is None or _match_key(f.dataset, keys) is not None]


def filter_rows(df, keys: list[str] | None):
    """Keep only rows whose gateway_id matches a selected key."""
    if keys is None or df.empty:
        return df
    wanted = {g for g in df["gateway_id"].dropna().astype(str).unique()
              if _match_key(g, keys) is not None}
    return df[df["gateway_id"].astype(str).isin(wanted)].reset_index(drop=True)


def _match_key(gateway_id: str, keys) -> str | None:
    """Find the key that identifies this gateway: exact, or same serial.

    Gateways report their id inconsistently across datasets — bare serial in one
    pull, `hostname-serial` in another — so a serial match counts as the same
    physical gateway.
    """
    if gateway_id in keys:
        return gateway_id
    serial = _serial(gateway_id)
    for key in keys:
        key = str(key)
        if key == serial or (serial and serial in key) or key in gateway_id:
            return key
    return None


def _lookup(gateway_id: str, mapping: dict[str, dict]) -> dict | None:
    if gateway_id in mapping:
        return mapping[gateway_id]
    serial = _serial(gateway_id)
    for key, value in mapping.items():
        if key == serial or (serial and serial in str(key)) or str(key) in gateway_id:
            return value
    return None


def _prompt(gateway_id: str, index: int) -> dict:
    print(f"\nUnmapped gateway {gateway_id!r} — not in subjects.yaml.", file=sys.stderr)
    label = input(f"  label [Subject {chr(ord('A') + index)}]: ").strip() \
        or f"Subject {chr(ord('A') + index)}"
    runtime = input("  runtime (e.g. CPython / Nuitka) []: ").strip()
    return {"label": label, "runtime": runtime, "notes": ""}


def resolve(
    gateway_ids: list[str],
    overrides: dict[str, str] | None = None,
    config_path: Path | str = DEFAULT_CONFIG,
    interactive: bool | None = None,
    persist: bool = True,
) -> dict[str, Subject]:
    """Resolve every gateway_id to a Subject, prompting or failing if unmapped."""
    mapping = load_config(config_path)
    overrides = overrides or {}
    if interactive is None:
        interactive = sys.stdin.isatty()

    resolved: dict[str, Subject] = {}
    learned: dict[str, dict] = {}
    unmapped: list[str] = []

    for i, gid in enumerate(dict.fromkeys(str(g) for g in gateway_ids)):
        key = _match_key(gid, overrides)
        if key is not None:
            label, runtime = overrides[key], ""
            # "Subject A (CPython)" carries the runtime in parentheses.
            if label.endswith(")") and "(" in label:
                label, runtime = label[:-1].split("(", 1)
                label, runtime = label.strip(), runtime.strip()
            resolved[gid] = Subject(gid, label, runtime)
            continue
        entry = _lookup(gid, mapping)
        if entry is None and interactive:
            entry = _prompt(gid, i)
            learned[gid] = entry
        if entry is None:
            unmapped.append(gid)
            continue
        resolved[gid] = Subject(
            gid, entry.get("label", gid), entry.get("runtime", ""), entry.get("notes", "")
        )

    if unmapped:
        raise SubjectResolutionError(
            "no subject mapping for: " + ", ".join(unmapped) + "\n"
            "Add them to " + str(config_path) + ", or pass "
            + " ".join(f"--subject {g}='Subject X'" for g in unmapped)
        )

    if learned and persist:
        mapping.update(learned)
        save_config(mapping, config_path)
        print(f"saved {len(learned)} new mapping(s) to {config_path}", file=sys.stderr)

    return resolved


def label_column(df, subjects: dict[str, Subject]):
    """Add a `subject` column derived from `gateway_id`."""
    out = df.copy()
    out["subject"] = out["gateway_id"].map(
        lambda g: subjects[str(g)].display if str(g) in subjects else str(g)
    )
    return out


def canonicalize(df, subjects: dict[str, Subject]):
    """Collapse every gateway_id spelling of one subject into a single series.

    The raw value is preserved in `gateway_id_raw`; `gateway_id` becomes the
    subject's display name. This runs before cleaning and joining, so that a
    gateway that reported itself as `12345673049` in one dataset and
    `gw-12345673049` in another is one series everywhere downstream rather
    than two half-length ones that fail to join.
    """
    if df.empty:
        return df
    out = df.copy()
    out["gateway_id_raw"] = out["gateway_id"]
    out["gateway_id"] = out["gateway_id"].map(
        lambda g: subjects[str(g)].display if str(g) in subjects else str(g)
    ).astype("string")
    return out


def to_frame(subjects: dict[str, Subject]):
    import pandas as pd
    return pd.DataFrame([asdict(s) for s in subjects.values()])
