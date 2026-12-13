"""Display imported experiment results in the project's main notebook."""

from collections import defaultdict
from dataclasses import asdict
from html import escape
from io import BytesIO
from pathlib import Path

from IPython.display import HTML, Image, display

from .accuracy import ACCURACY_NAMES, accuracy_figures, archived_accuracy_metrics
from .artifacts import read_json
from .layer_readouts import layer_readout_figures
from .layers import layer_profile_figure, read_layer_profiles
from .results import Metric, read_metrics, visible_directories
from .style import figure_style, save_figure


def display_table(headings, rows):
    header = "".join(f"<th>{escape(heading)}</th>" for heading in headings)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    display(HTML(f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"))


@figure_style()
def display_metric_charts(metrics: list[Metric]) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    panels = defaultdict(list)
    for metric in metrics:
        panel = (metric.benchmark, metric.split, metric.protocol, metric.name, metric.depth is not None)
        panels[panel].append(metric)

    for (benchmark, split, protocol, name, has_depth), measurements in sorted(panels.items()):
        height = 4 if has_depth else max(3, 1.6 + 0.4 * len(measurements))
        figure = Figure(figsize=(9, height), constrained_layout=True)
        axes = figure.subplots()
        axes.set_title(f"{benchmark} · {split} · {protocol}")
        if has_depth:
            series = defaultdict(list)
            for metric in measurements:
                series[(metric.run_id, metric.method)].append((metric.depth, metric.value))
            for (run_id, method), points in sorted(series.items()):
                depths, values = zip(*sorted(points))
                axes.plot(depths, values, marker="o", label=f"{method} · {run_id}")
            axes.set_xlabel("Recurrent depth")
            axes.set_ylabel(name)
            axes.xaxis.set_major_locator(MaxNLocator(integer=True))
            axes.legend()
        else:
            labels = [f"{metric.method} · {metric.run_id}" for metric in measurements]
            positions = range(len(measurements))
            axes.plot([metric.value for metric in measurements], positions, "o")
            axes.set_yticks(list(positions), labels)
            axes.invert_yaxis()
            axes.set_xlabel(name)
        with BytesIO() as buffer:
            save_figure(figure, buffer, format="png", dpi=125)
            display(Image(data=buffer.getvalue(), format="png"))


@figure_style()
def display_layer_profiles(runs: list[Path]) -> None:
    available = [run for run in runs if (run / "artifacts" / "layer_spectra.json").is_file()]
    if not available:
        return
    display(HTML("<h3>Physical-layer spectral metrics</h3>"))
    for run in available:
        try:
            summary = read_layer_profiles(run)
            for cohort in summary["cohorts"]:
                figure = layer_profile_figure(cohort)
                with BytesIO() as buffer:
                    save_figure(figure, buffer, format="png", dpi=125)
                    display(HTML(f"<h4>{escape(run.name)}</h4>"))
                    display(Image(data=buffer.getvalue(), format="png"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Unable to read layer metrics for {run.name!r}. {error}")


@figure_style()
def display_accuracy_charts(metrics: list[Metric]) -> None:
    runs = defaultdict(list)
    for row in metrics:
        if row.name in ACCURACY_NAMES:
            runs[row.run_id].append(asdict(row))
    if runs:
        display(HTML("<h3>Accuracy and changes by recurrent depth</h3>"))
    for run_id, rows in runs.items():
        for _, figure in accuracy_figures(rows):
            with BytesIO() as buffer:
                save_figure(figure, buffer, format="png", dpi=125)
                display(HTML(f"<h4>{escape(run_id)}</h4>"))
                display(Image(data=buffer.getvalue(), format="png"))


@figure_style()
def display_layer_readouts(runs: list[Path]) -> None:
    available = [(run, run / "artifacts" / "layer_readout.json") for run in runs]
    available = [(run, artifact) for run, artifact in available if artifact.is_file()]
    if available:
        display(HTML("<h3>Predictions by physical layer and recurrent depth</h3>"))
    for run, artifact in available:
        try:
            for name, figure in layer_readout_figures(read_json(artifact)):
                with BytesIO() as buffer:
                    save_figure(figure, buffer, format="png", dpi=125)
                    display(HTML(f"<h4>{escape(run.name)} · {escape(Path(name).stem)}</h4>"))
                    display(Image(data=buffer.getvalue(), format="png"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Unable to read layer readouts for {run.name!r}. {error}")


def display_spectral_comparison(reports):
    rows = []
    for report in reports:
        comparison = report["transition_comparison"]
        for layer in comparison["layers"]:
            if layer["layer"] != comparison["primary_layer"]:
                continue
            for name, cohort in layer["cohorts"].items():
                scores = [cohort.get(method, {}).get("auroc") for method in ("baseline", "spectral", "full_gram", "full_gram_spectral")]
                rows.append((report["run_id"], name, f"{cohort['events']}/{cohort['n']}",
                             *(f"{score:.3f}" if score is not None else "—" for score in scores)))
    if rows:
        display(HTML("<h3>Held-out AUROC at the primary layer</h3>"))
        display_table(("Run", "Cohort", "Events / eligible", "Baseline", "With entropy", "Full Gram", "Full Gram with entropy"), rows)


def show_results(results_root: Path, selected_version: str | None) -> None:
    versions = {folder.name: folder for folder in visible_directories(results_root)}
    if versions:
        print("Imported versions", ", ".join(versions), sep="\n")
    if selected_version is None:
        print("The research version is awaiting assignment.")
        return
    if selected_version not in versions:
        print(f"Awaiting imported runs for {selected_version!r}.")
        return

    print(f"Showing research version {selected_version!r}.")
    version_dir = versions[selected_version]
    derived = version_dir / "_analysis"
    runs = [run for run in visible_directories(version_dir) if run != derived]
    paths = [run / "artifacts" / "spectral_study.json" for run in runs]
    paths.extend(path / "spectral_study.json" for path in visible_directories(derived))
    display_spectral_comparison([read_json(path) for path in paths if path.is_file()])
    if derived.is_dir():
        display(HTML("<h3>Local analyses of archived runs</h3>"))
        for analysis in visible_directories(derived):
            report_path = analysis / "spectral_study.json"
            if report_path.is_file():
                report = read_json(report_path)
                display(HTML(f"<h4>{escape(analysis.name)} · source {escape(report['run_id'])}</h4>"))
                for image in sorted((analysis / "figures").glob("*.png")):
                    display(Image(filename=str(image)))
    if not runs:
        print("This version is awaiting imported runs.")
        return

    display_table(
        ("Run ID", "Artifacts"),
        (
            (run.name, ", ".join(path.name for path in sorted(run.iterdir())) or "Empty run directory")
            for run in runs
        ),
    )

    display_layer_readouts(runs)
    display_layer_profiles(runs)

    metrics = []
    for run in runs:
        try:
            saved = read_metrics(run)
            metrics.extend(saved)
            metrics.extend(archived_accuracy_metrics(run, saved))
        except FileNotFoundError:
            print(f"{run.name!r} is awaiting metrics.json.")
        except (OSError, ValueError, OverflowError, KeyError, TypeError) as error:
            print(f"Unable to read metrics for {run.name!r}. {error}")

    if metrics:
        display_accuracy_charts(metrics)
        display(HTML("<h3>Recurrent-depth and aggregate metrics</h3>"))
        display_table(
            ("Run", "Benchmark", "Split", "Protocol", "Method", "Metric", "Depth", "N", "Value"),
            (
                (m.run_id, m.benchmark, m.split, m.protocol, m.method, m.name,
                 m.depth if m.depth is not None else "—", m.n, f"{m.value:.6g}")
                for m in metrics
            ),
        )
        display_metric_charts([row for row in metrics if row.name not in ACCURACY_NAMES])

    for run in runs:
        for figure in sorted((run / "figures").glob("*.png")):
            if figure.is_file() and not figure.name.endswith(("_layer_profiles.png", "_accuracy.png", "_layer_readout.png")):
                display(HTML(f"<h4>{escape(run.name)} · {escape(figure.stem)}</h4>"))
                try:
                    display(Image(filename=str(figure)))
                except OSError as error:
                    print(f"Unable to read {figure.name!r}. {error}")
