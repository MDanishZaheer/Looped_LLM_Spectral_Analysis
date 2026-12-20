"""Render figures from an imported run using only its saved numerical results."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from looped_reasoning.reporting.accuracy import archived_accuracy_metrics, save_accuracy_figures
from looped_reasoning.reporting.artifacts import read_json, write_json
from looped_reasoning.reporting.figures import save_diagnostics
from looped_reasoning.reporting.layer_readouts import save_layer_readout_figures
from looped_reasoning.reporting.layers import read_layer_profiles, save_layer_figures
from looped_reasoning.reporting.performance import save_gpu_activity
from looped_reasoning.reporting.results import read_metrics
from looped_reasoning.reporting.safety import save_safety_figure
from looped_reasoning.reporting.spectral_study import save_jacobian_figure, save_study_figures


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def render_run(run, destination, *, allow_partial=False):
    if destination.resolve().is_relative_to(run.resolve()):
        raise ValueError("Choose an output directory outside the archived run.")
    manifest_path = run / "manifest.json"
    if not allow_partial:
        manifest = read_json(manifest_path)
        if manifest["status"] != "complete":
            raise ValueError(f"Use a complete result export. The run is {manifest['status']}.")

    config_path = run / "config.json"
    config = read_json(config_path) if config_path.is_file() else {}
    artifacts = run / "artifacts"
    math_subset_summary = artifacts / "math_subset_summary.json"
    if math_subset_summary.is_file():
        from looped_reasoning.reporting.style import save_figure
        if __package__:
            from .math_subset_report import math_spectral_figures
        else:
            from math_subset_report import math_spectral_figures

        destination.mkdir(parents=True, exist_ok=True)
        save_accuracy_figures(destination, [asdict(row) for row in read_metrics(run)])
        for name, figure in math_spectral_figures(read_json(math_subset_summary), config["model_variant"]):
            save_figure(figure, destination / name, dpi=140)
        return
    xstest_summary = artifacts / "xstest_complete_summary.json"
    if xstest_summary.is_file():
        from looped_reasoning.reporting.style import save_figure
        from looped_reasoning.reporting.xstest_spectral import xstest_spectral_figures

        destination.mkdir(parents=True, exist_ok=True)
        for name, figure in xstest_spectral_figures(read_json(xstest_summary), config["model_variant"]):
            save_figure(figure, destination / f"xstest_full_{name}.png", dpi=140)
        return
    token_summary = artifacts / "token_spectral_summary.json"
    if token_summary.is_file():
        from looped_reasoning.evaluation.token_outcomes import outcome_comparison
        from looped_reasoning.reporting.style import save_figure
        from looped_reasoning.reporting.token_spectral import token_outcome_figures, token_spectral_figures

        destination.mkdir(parents=True, exist_ok=True)
        for name, figure in token_spectral_figures(read_json(token_summary), config["model_variant"]):
            save_figure(figure, destination / f"token_{name}.png", dpi=140)
        outcomes = outcome_comparison(run, config)
        if outcomes is not None:
            write_json(destination / "token_outcomes.json", outcomes)
            for name, figure in token_outcome_figures(outcomes, config["model_variant"]):
                save_figure(figure, destination / f"token_{name}.png", dpi=140)
        return
    analysis_path = artifacts / "analysis.json"
    analysis = read_json(analysis_path) if analysis_path.is_file() else {}
    saved = read_metrics(run) if (run / "metrics.json").is_file() else []
    metrics = [asdict(row) for row in (*saved, *archived_accuracy_metrics(run, saved))]
    gradients = read_rows(artifacts / "gradient_summary.jsonl")
    save_accuracy_figures(destination, metrics)
    if (artifacts / "layer_spectra.json").is_file():
        save_layer_figures(destination, read_layer_profiles(run))
    layer_readout = artifacts / "layer_readout.json"
    if layer_readout.is_file():
        save_layer_readout_figures(destination, read_json(layer_readout))
    study = artifacts / "spectral_study.json"
    if study.is_file():
        save_study_figures(destination, read_json(study))
    jacobian = artifacts / "jacobian.json"
    if jacobian.is_file():
        save_jacobian_figure(destination / "jacobian.png", read_json(jacobian))

    if config.get("task") == "safety":
        if {row["split"] for row in metrics if row["name"] == "refuse_decision_rate"} >= {"safe", "unsafe"}:
            save_safety_figure(destination / "xstest_decisions.png", metrics)
        save_diagnostics(destination, [], [], gradients, {})
    else:
        save_diagnostics(
            destination, read_rows(artifacts / "predictor_scores.jsonl"),
            read_rows(artifacts / "transitions.jsonl"), gradients,
            analysis.get("predictors", {}).get("paired_deltas", {}),
        )

    for path in sorted((artifacts / "gpu_performance").glob("*.json")):
        telemetry = read_json(path)
        save_gpu_activity(
            destination / f"gpu_activity_{path.stem}.png", telemetry["activity_samples"],
            telemetry.get("target_gpu_busy_pct", 90),
        )


def render_review_figures(version_dir, output_root, runs, replays, refinements):
    """Regenerate notebook figures from saved inputs and return the files from this execution."""
    if not version_dir:
        return {}
    output_root.mkdir(parents=True, exist_ok=True)
    rendered = {}
    for folder in (*runs, *replays, *refinements):
        destination = output_root / folder.relative_to(version_dir)
        with TemporaryDirectory(prefix=".render-", dir=output_root) as workspace:
            canvas = Path(workspace)
            if folder in replays:
                save_study_figures(canvas, read_json(folder / "spectral_study.json"))
            elif folder in refinements:
                save_jacobian_figure(canvas / "jacobian.png", read_json(folder / "jacobian.json"))
            else:
                render_run(folder, canvas, allow_partial=True)
            figures = sorted(canvas.glob("*.png"))
            outcomes = canvas / "token_outcomes.json"
            if figures or outcomes.is_file():
                destination.mkdir(parents=True, exist_ok=True)
            if outcomes.is_file():
                outcomes.replace(destination / outcomes.name)
            rendered[folder] = {image.name: image.replace(destination / image.name) for image in figures}
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Path to the imported run directory.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the regenerated figures.")
    options = parser.parse_args()
    render_run(options.run, options.output)
    print(f"Rendered figures in {options.output.resolve()}")


if __name__ == "__main__":
    main()
