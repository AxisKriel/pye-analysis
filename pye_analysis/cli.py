"""Command-line entry point (python-fire).

    pye-analysis datasets                       # what is on disk
    pye-analysis validate  --dataset 12345673005_20260913
    pye-analysis kpis      --start 2026-09-01 --end 2026-09-13
    pye-analysis plot      --panel process_cpu --formats png,pdf
    pye-analysis report    --start 2026-09-01 --end 2026-09-13 --notebook --execute
    pye-analysis notebook  --out out/sept --execute
    pye-analysis subjects  --assign "gw-12345673012=Subject A (CPython)"

Shared options: --data, --dataset, --start, --end, --subject, --config,
--cpu-threshold, --granularity, --out. Dates are inclusive at both ends; a bare
`--end` date covers that whole day.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd

from . import notebook as nb_mod
from . import discover, pipeline, report, subjects as subjects_mod
from .constants import CPU_SPIKE_PCT, DEFAULT_RESAMPLE

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data"
DEFAULT_OUT = Path("out")


def _print(df: pd.DataFrame, empty: str = "(nothing)") -> None:
    if df is None or len(df) == 0:
        print(empty)
        return
    with pd.option_context("display.width", 200, "display.max_columns", 40,
                           "display.max_rows", 200):
        print(df.to_string(index=False))


def _tuple(value, default: tuple[str, ...]) -> tuple[str, ...]:
    """Accept `png`, `png,svg` or ('png','svg') from the command line."""
    if value is None:
        return default
    if isinstance(value, str):
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return tuple(str(v) for v in value)


class Cli:
    """ETL, KPI and plotting pipeline for pyemon telemetry."""

    def __init__(
        self,
        data: str = str(DEFAULT_DATA),
        dataset: str | None = None,
        start: str | None = None,
        end: str | None = None,
        subject=None,
        config: str = str(subjects_mod.DEFAULT_CONFIG),
        cpu_threshold: float = CPU_SPIKE_PCT,
        out: str = str(DEFAULT_OUT),
        yes: bool = False,
        include_archived: bool = False,
        granularity: str | None = None,
    ):
        self._data = data
        self._dataset = dataset
        self._start = start
        self._end = end
        # --subject GW=Label overrides a mapping; --subject N2,P names subjects
        # already in subjects.yaml. Either way the run is restricted to those
        # gateways: other datasets are skipped and never prompted for.
        self._overrides, selectors = subjects_mod.parse_subject_arg(subject)
        self._config = config
        self._only = subjects_mod.select_keys(selectors, self._overrides, config)
        self._cpu_threshold = float(cpu_threshold)
        self._out = out
        # Archived (`old/`) and `-test` datasets overlap the real windows, so
        # they are skipped unless asked for.
        self._include_archived = bool(include_archived)
        # --yes suppresses the interactive prompt for unmapped gateways, turning
        # an unmapped gateway into an error instead. Use it in scripts and CI.
        self._interactive = None if not yes else False
        # --granularity 1m aggregates samples into 1-minute wall-clock buckets
        # before cleaning, for pre-v1.5 data whose stamps drift off the grid.
        # Parsed here so a bad value fails before any data is read.
        from . import load as load_mod
        load_mod.parse_granularity(granularity)
        self._granularity = None if granularity in (None, "") else str(granularity)

    # --- helpers ---------------------------------------------------------

    def _run(self) -> pipeline.Result:
        return pipeline.run(
            data_root=self._data, dataset=self._dataset,
            start=self._start, end=self._end,
            subject_overrides=self._overrides, config_path=self._config,
            cpu_threshold=self._cpu_threshold, interactive=self._interactive,
            include_archived=self._include_archived,
            granularity=self._granularity, only=self._only,
        )

    def _outdir(self, suffix: str = "") -> Path:
        path = Path(self._out)
        if suffix:
            path = path / suffix
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _params(self, outdir: Path, resample: str | None) -> dict:
        return {
            "data_root": str(Path(self._data).resolve()),
            "dataset": self._dataset,
            "start": self._start, "end": self._end,
            "cpu_threshold": self._cpu_threshold,
            "include_archived": self._include_archived,
            "granularity": self._granularity,
            "only": self._only,
            "resample": resample,
            "outdir": str(outdir.resolve()),
        }

    # --- commands --------------------------------------------------------

    def datasets(self, detail: bool = False):
        """List the pyemon datasets found under --data, with their date spans."""
        files = discover.scan_root(Path(self._data),
                                   include_archived=self._include_archived)
        files = discover.select(files, dataset=self._dataset)
        _print(discover.inventory(files) if detail else discover.summarise(files),
               f"no pyemon CSVs under {self._data}")

    def subjects(self, assign=None, show: bool = True):
        """Show or edit the gateway -> subject mapping.

        `--assign "GATEWAY=Label"` writes an entry into subjects.yaml; repeat by
        passing a comma-separated list or a dict.
        """
        mapping = subjects_mod.load_config(self._config)
        if assign:
            for gateway, label in subjects_mod.parse_overrides(assign).items():
                runtime = ""
                if "(" in label and label.endswith(")"):
                    label, runtime = label[:-1].split("(", 1)
                    label, runtime = label.strip(), runtime.strip()
                mapping[gateway] = {"label": label, "runtime": runtime, "notes": ""}
            path = subjects_mod.save_config(mapping, self._config)
            print(f"wrote {path}")
        if show:
            _print(pd.DataFrame(
                [{"gateway_id": k, **v} for k, v in sorted(mapping.items())]),
                "no subjects configured yet — they will be prompted for on first run")

    def validate(self):
        """Load the window and report integrity findings without cleaning it."""
        from .validate import run_all

        files = discover.select(
            discover.scan_root(Path(self._data),
                               include_archived=self._include_archived),
            dataset=self._dataset,
            start=pd.Timestamp(self._start).date() if self._start else None,
            end=pd.Timestamp(self._end).date() if self._end else None)
        files = subjects_mod.filter_files(files, self._only)
        if not files:
            print(f"no pyemon CSVs matched under {self._data}", file=sys.stderr)
            return 1
        from . import load as load_mod
        system = subjects_mod.filter_rows(load_mod.trim_range(
            load_mod.load_many(files, "system"), self._start, self._end), self._only)
        process = subjects_mod.filter_rows(load_mod.trim_range(
            load_mod.load_many(files, "process"), self._start, self._end), self._only)
        print(f"{len(system):,} system rows, {len(process):,} process rows "
              f"from {len(files)} file(s)\n")
        findings = run_all(system, process, aggregated=self._granularity is not None)
        _print(findings, "no findings — data passes every integrity check")
        return 0 if (findings.empty or (findings["severity"] != "error").all()) else 2

    def clean(self, export: bool = False, formats: str | None = None):
        """Run the ETL and print the cleaning ledger; optionally export frames."""
        result = self._run()
        for rep in result.reports:
            print(rep)
        if export:
            written = pipeline.export_tables(
                result, self._outdir(), _tuple(formats, ("csv", "parquet")))
            print("\n" + "\n".join(str(p) for p in written))

    def kpis(self, export: bool = False, detail: bool = False):
        """Compute the KPI table for the window."""
        result = self._run()
        _print(result.kpis if detail
               else result.comparison.drop(columns=["better"], errors="ignore"))
        if export:
            outdir = self._outdir()
            result.kpis.to_csv(outdir / "kpis.csv", index=False)
            result.comparison.to_csv(outdir / "kpi_comparison.csv", index=False)
            print(f"\nwrote {outdir}/kpis.csv and {outdir}/kpi_comparison.csv")

    def plot(self, panel: str | None = None, formats: str | None = None,
             resample: str | None = DEFAULT_RESAMPLE):
        """Render figures into --out. `--panel NAME` renders one panel only."""
        result = self._run()
        panels = None
        if panel:
            wanted = {p.strip() for p in panel.split(",")}
            panels = [p for p in pipeline.PANELS if p.name in wanted]
            if not panels:
                names = ", ".join(p.name for p in pipeline.PANELS)
                raise SystemExit(f"unknown panel {panel!r}; available: {names}")
        made = pipeline.build_figures(
            result, self._outdir(), _tuple(formats, ("png", "svg")),
            resample=None if resample in ("", "none") else resample, panels=panels)
        for fig in made:
            print(fig["paths"][0])
        print(f"\n{len(made)} figure(s) in {self._outdir()}")

    def notebook(self, path: str | None = None, execute: bool = False,
                 resample: str | None = DEFAULT_RESAMPLE):
        """Generate a runnable notebook for this window (optionally execute it)."""
        outdir = self._outdir()
        target = Path(path) if path else outdir / "analysis.ipynb"
        nb = nb_mod.build(self._params(outdir, resample), self._overrides)
        written = nb_mod.write(nb, target)
        print(f"wrote {written}")
        if execute:
            print("executing...")
            nb_mod.execute(written)
            print(f"executed {written}")
        return str(written)

    def report(self, formats: str | None = None, tables: str | None = None,
               resample: str | None = DEFAULT_RESAMPLE,
               notebook: bool = True, execute: bool = False,
               title: str = "PYE telemetry report"):
        """Full run: ETL, KPIs, figures, tables, HTML report and notebook."""
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        outdir = self._outdir(stamp)
        result = self._run()

        for rep in result.reports:
            print(rep)
        if not result.findings.empty:
            print()
            _print(result.findings)

        figures = pipeline.build_figures(
            result, outdir, _tuple(formats, ("png", "svg")),
            resample=None if resample in ("", "none") else resample)
        written = pipeline.export_tables(result, outdir, _tuple(tables, ("csv", "parquet")))
        html_path = report.render(result, figures, outdir, title=title)

        if notebook:
            nb = nb_mod.build(self._params(outdir, resample), self._overrides)
            nb_path = nb_mod.write(nb, outdir / "analysis.ipynb")
            if execute:
                nb_mod.execute(nb_path)
            print(f"\nnotebook: {nb_path}")

        print(f"\n{len(figures)} figures, {len(written)} tables")
        print(f"report:   {html_path}")
        return str(html_path)


def main() -> None:
    import fire

    fire.Fire(Cli, name="pye-analysis")
