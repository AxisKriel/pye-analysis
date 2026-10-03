"""Stage 6 — the HTML report.

A single self-describing page: run parameters, integrity findings, the cleaning
ledger, the KPI comparison table and every figure. Figures are referenced by
relative path, so the report directory is the deliverable and moves as a unit.

The KPI table is the report's table view: every number that appears in a figure
is also readable as text, which is what makes the low-contrast palette slots and
the colour encoding accessible.
"""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

import pandas as pd

from .pipeline import Result

CSS = """
:root { color-scheme: light; --surface:#fcfcfb; --panel:#ffffff; --ink:#0b0b0b;
        --ink2:#52514e; --line:#dedddb; --accent:#2a78d6; --warn:#eda100;
        --error:#e34948; }
* { box-sizing: border-box; }
body { margin:0; background:var(--surface); color:var(--ink);
       font:14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.wrap { max-width: 1100px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 24px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 16px; margin: 40px 0 12px; padding-bottom: 6px;
     border-bottom: 1px solid var(--line); }
h3 { font-size: 13px; margin: 24px 0 8px; color: var(--ink2); font-weight: 600; }
.sub { color: var(--ink2); margin: 0 0 24px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); }
th { color: var(--ink2); font-weight: 600; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tablewrap { overflow-x: auto; }
figure { margin: 0 0 28px; background: var(--panel); border: 1px solid var(--line);
         border-radius: 8px; padding: 12px; }
figure img { width: 100%; height: auto; display: block; }
figcaption { color: var(--ink2); font-size: 12px; margin-top: 8px; }
.badge { display:inline-block; padding:1px 7px; border-radius:99px; font-size:11px;
         font-weight:600; }
.badge.OK { background:#e6f4ee; color:#0a6b4a; }
.badge.unexpected { background:#fdeceb; color:#8f2220; }
.sev-error { color: var(--error); font-weight: 600; }
.sev-warning { color: #8a6100; font-weight: 600; }
.sev-info { color: var(--ink2); }
dl.params { display:grid; grid-template-columns: max-content 1fr; gap: 4px 16px;
            font-size: 13px; margin: 0; }
dl.params dt { color: var(--ink2); }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
.empty { color: var(--ink2); font-style: italic; }
@media (max-width: 640px) { .wrap { padding: 20px 14px 60px; } }
"""


def _table(df: pd.DataFrame, float_fmt: str = "{:,.4g}") -> str:
    if df is None or df.empty:
        return '<p class="empty">nothing to report</p>'
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    head = "".join(
        f'<th class="{"num" if c in numeric else ""}">{html.escape(str(c))}</th>'
        for c in df.columns)
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            value = row[c]
            if c in numeric and pd.notna(value):
                text = float_fmt.format(value)
            elif pd.isna(value):
                text = "—"
            else:
                text = html.escape(str(value))
            if c == "flag" and text in ("OK", "unexpected"):
                text = f'<span class="badge {text}">{text}</span>'
            if c == "severity":
                text = f'<span class="sev-{html.escape(str(value))}">{text}</span>'
            cells.append(f'<td class="{"num" if c in numeric else ""}">{text}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return ('<div class="tablewrap"><table><thead><tr>' + head
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def _figures(figures: list[dict], outdir: Path) -> str:
    blocks = []
    for fig in figures:
        png = next((p for p in fig["paths"] if p.suffix == ".png"), fig["paths"][0])
        others = [p for p in fig["paths"] if p != png]
        extra = ""
        if others:
            links = " · ".join(
                f'<a href="{html.escape(p.relative_to(outdir).as_posix())}">{p.suffix[1:]}</a>'
                for p in others)
            extra = f" — also as {links}"
        blocks.append(
            f'<figure><img src="{html.escape(png.relative_to(outdir).as_posix())}" '
            f'alt="{html.escape(fig["title"])}">'
            f'<figcaption>{html.escape(fig["title"])}{extra}</figcaption></figure>')
    return "".join(blocks) or '<p class="empty">no figures produced</p>'


def render(result: Result, figures: list[dict], outdir: Path | str,
           title: str = "PYE telemetry report") -> Path:
    """Write `index.html` into `outdir` and return its path."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    params = dict(result.params)
    params["generated"] = dt.datetime.now().isoformat(timespec="seconds")
    params["gateways"] = ", ".join(
        f"{s.gateway_id} = {s.display}" for s in result.subjects.values())
    params["files loaded"] = str(len(result.files))
    param_html = "".join(
        f"<dt>{html.escape(str(k))}</dt><dd><code>{html.escape(str(v))}</code></dd>"
        for k, v in params.items() if v not in (None, ""))

    span = ""
    if not result.system.empty:
        span = (f'{result.system["timestamp"].min()} to '
                f'{result.system["timestamp"].max()}')

    comparison = result.comparison.drop(columns=["better"], errors="ignore")

    body = f"""<div class="wrap">
<h1>{html.escape(title)}</h1>
<p class="sub">{html.escape(span)} · {len(result.system):,} system and
{len(result.process):,} process samples after cleaning</p>

<h2>Run parameters</h2>
<dl class="params">{param_html}</dl>

<h2>Data integrity findings</h2>
<p class="sub">Checks from brief §2.1 and coverage. Findings are reported, never
cleaned away — in v1.5 data each one indicates a real fault.</p>
{_table(result.findings)}

<h2>Cleaning ledger</h2>
<p class="sub">Every row removed or value nulled, by rule. Per-rule counts
overlap; the rows-in/rows-out pair is the authoritative total.</p>
{_table(result.clean_report_frame, "{:,.0f}")}

<h2>KPI comparison</h2>
<p class="sub">Computed on the cleaned window (brief §6). <code>flag</code> is OK
when the subject expected to be better actually is.</p>
{_table(comparison)}

<h2>Figures</h2>
{_figures(figures, outdir)}

<h2>Per-gateway KPI detail</h2>
{_table(result.kpis.drop(columns=["formula"], errors="ignore"))}
</div>"""

    page = (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")
    path = outdir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
