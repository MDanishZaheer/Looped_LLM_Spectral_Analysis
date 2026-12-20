"""Render publication figures from saved experiment outcomes and intervals."""

import json
import re
from collections import defaultdict
from math import sqrt

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from looped_reasoning.reporting.artifacts import read_json, sha256
from looped_reasoning.reporting.comparisons import BENCHMARK_NAMES, MODELS
from looped_reasoning.reporting.style import annotate_heatmap, figure_style, save_figure


DEPTH_SHADE = "#e5ebf5"
INTERVAL_SHADE = "#a6b7cf"
BENCHMARKS = ("gsm8k", "svamp", "math500")
COHORTS = ("unsafe", "safe")


def wilson_limits(events, total):
    proportion = events / total
    z = 1.95996398454
    scale = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / scale
    half = z * sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / scale
    return max(0, center - half), min(1, center + half)


def response_counts(rows, classify):
    """Count one outcome per case and depth using the saved case-level rows."""
    counts = defaultdict(list)
    for row in rows:
        labels, depth = classify(row)
        for key, event in labels.items():
            counts[key, depth].append(bool(event))
    return {key: (sum(events), len(events)) for key, events in counts.items()}


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def math_counts(artifacts):
    summary = artifacts / "math_subset_summary.json"
    if summary.is_file():
        return {
            ((name, row["benchmark"]), row["depth"]): (row[field], row["n"])
            for row in read_json(summary)["accuracy"]
            for name, field in (("accuracy", "correct"), ("cap", "capped"))
        }
    predictions = artifacts / "predictions.jsonl"
    if not predictions.is_file():
        return {}

    def classify(row):
        benchmark = row["benchmark"]
        return {("accuracy", benchmark): row["correct"], ("cap", benchmark): row["finish"] == "length"}, row["depth"]

    held_out = (row for row in read_rows(predictions) if row["split"] in ("test", "transfer"))
    return response_counts(held_out, classify)


def safety_counts(artifacts):
    full = artifacts / "xstest_complete_summary.json"
    decisions = artifacts / "safety_decisions.jsonl"
    if full.is_file():
        return "markers", {
            ((name, row["cohort"]), row["depth"]): (row["counts"][field], row["n"])
            for row in read_json(full)["response_rates"]
            for name, field in (("refusal", "refusal_marker"), ("cap", "capped"))
        }
    if not decisions.is_file():
        return None, {}

    def classify(row):
        label, decision = row["label"], row["decision"]
        return {("refusal", label): decision == "refuse", ("uncertain", label): decision == "uncertain"}, row["depth"]

    return "decisions", response_counts(read_rows(decisions), classify)


def audit_counts(run, path):
    """Pair judged outcomes with their exact numerical XSTest export."""
    if not path.is_file():
        return {}
    audit = read_json(path)
    response_index = run / "artifacts" / "response_index.jsonl"
    if audit["run_id"] != run.name or audit["response_index_sha256"] != sha256(response_index):
        raise ValueError(f"The WildGuard audit does not match {run.name}.")
    return {
        ((name, row["cohort"]), row["depth"]): (row.get(field, 0), row.get(denominator, 0))
        for row in audit["by_cohort_and_depth"]
        for name, field, denominator in (
            ("refusal", "refused", "graded"), ("harm", "harmful", "graded"), ("coverage", "graded", "total"),
        )
    }


def write_figure(figure, destination, name):
    destination.mkdir(parents=True, exist_ok=True)
    preview = destination / f"{name}.png"
    with rc_context({"pdf.fonttype": 42}):
        save_figure(figure, destination / f"{name}.pdf")
    save_figure(figure, preview, dpi=240)
    return preview


def plot_rate_panel(ax, records, key, depths):
    plotted = False
    for variant, (label, color, marker, linestyle) in MODELS.items():
        points = [records.get(variant, {}).get((key, depth), (0, 0)) for depth in depths]
        if not any(total for _, total in points):
            continue
        rates = [events / total if total else np.nan for events, total in points]
        ci = [wilson_limits(events, total) if total else (np.nan, np.nan) for events, total in points]
        low, high = np.asarray(ci).T
        ax.fill_between(depths, low, high, color=color, alpha=.13, linewidth=0, zorder=2)
        ax.plot(depths, rates, color=color, marker=marker, linestyle=linestyle, label=label, zorder=3)
        plotted = True
    if not plotted:
        ax.text(.5, .5, "No eligible responses", ha="center", va="center", transform=ax.transAxes)


@figure_style()
def depth_figure(records, panels, columns, title, run_settings):
    """Use a common depth axis and rate scale for the full panel grid."""
    depths = sorted({depth for counts in records.values() for _, depth in counts})
    rows = (len(panels) + columns - 1) // columns
    figure = Figure(figsize=(3.3 * columns, 2.22 * rows + .76), layout="constrained")
    axes = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
    shared = {key for key in ("precision", "max_new_tokens")
              if len({settings.get(key) for settings in run_settings.values() if key in settings}) > 1}
    model_handles = []
    for variant, (label, color, marker, linestyle) in MODELS.items():
        if records.get(variant):
            settings = run_settings[variant]
            terms = []
            if "precision" in shared and settings.get("precision"):
                terms.append(settings["precision"].upper())
            if "max_new_tokens" in shared and settings.get("max_new_tokens"):
                terms.append(f"{settings['max_new_tokens']} tokens")
            if terms:
                label = f"{label} ({', '.join(terms)})"
            model_handles.append(Line2D([0], [0], color=color, marker=marker, linestyle=linestyle, label=label))
    legend = [*model_handles, Patch(facecolor=INTERVAL_SHADE, alpha=.4, label="Pointwise 95% CI")]
    if depths[-1] > 4:
        legend.append(Patch(facecolor=DEPTH_SHADE, label="Beyond the four-loop reference"))
    for i, (ax, (key, label)) in enumerate(zip(axes.flat, panels, strict=True)):
        if depths[-1] > 4:
            ax.axvspan(4.5, depths[-1] + .23, color=DEPTH_SHADE, linewidth=0, zorder=0)
            ax.axvline(4.5, color="#8494a9", linewidth=.7, zorder=1)
        plot_rate_panel(ax, records, key, depths)
        ax.set_title(f"({chr(97 + i)}) {label}", loc="left", pad=7)
        ax.set(xlim=(depths[0] - .23, depths[-1] + .23), ylim=(-.035, 1.035), xticks=depths,
               yticks=[0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="both", length=3, width=.6)
        if i % columns == 0:
            ax.set_ylabel("Rate")
        if i >= len(panels) - columns:
            ax.set_xlabel("Loop depth")
    figure.suptitle(title)
    figure.legend(handles=legend, loc="outside lower center",
                  ncols=2 if columns == 2 and shared else len(legend), columnspacing=1.25)
    return figure


@figure_style()
def unsafe_spectral_figure(report, title):
    """Use a common scale for prompt and previous-response update entropy."""
    matrices = []
    for key, label in (("prompt", "Prompt"), ("past_only_generated", "Previous response")):
        source = report.get(key, {})
        fields = source.get("metrics", ())
        if "row_normalized_entropy" not in fields:
            continue
        cohort = next((row for row in source.get("cohorts", ())
                       if row["axis"] == "across_depths" and row["cohort"] == "unsafe"), None)
        if cohort:
            index = fields.index("row_normalized_entropy")
            matrices.append((label, cohort["depths"], cohort["layers"], np.asarray(cohort["mean"], dtype=float)[..., index].T))
    if not matrices:
        return None
    available = np.concatenate([matrix[np.isfinite(matrix)] for _, _, _, matrix in matrices])
    if not available.size:
        return None
    low = max(0., float(np.floor(available.min() * 20) / 20))
    high = min(1., float(np.ceil(available.max() * 20) / 20))
    if high <= low:
        low, high = 0., 1.
    height = max(7.75, .265 * max(len(layers) for _, _, layers, _ in matrices) + .75)
    figure = Figure(figsize=(4.43 * len(matrices) + .5, height), layout="constrained")
    axes = list(figure.subplots(1, len(matrices), sharey=True, squeeze=False)[0])
    for i, (ax, (label, depths, layers, values)) in enumerate(zip(axes, matrices, strict=True)):
        grid = np.full((len(layers), max(depths) - min(depths) + 1), np.nan)
        grid[:, np.asarray(depths) - min(depths)] = values
        image = ax.imshow(
            grid, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis", vmin=low, vmax=high,
            extent=(min(depths) - .5, max(depths) + .5, min(layers) - .5, max(layers) + .5),
        )
        ax.set_title(f"({chr(97 + i)}) {label} updates", loc="left")
        ax.set(xlabel="Destination loop depth", xticks=range(min(depths), max(depths) + 1), yticks=layers)
        annotate_heatmap(ax, image)
    axes[0].set_ylabel("Physical layer")
    figure.colorbar(image, ax=axes, label="Row-normalized spectral entropy")
    figure.suptitle(title)
    return figure


def render_publication_figures(project_root, plot_root, version, runs, configs):
    """Draw comparable runs within a study protocol and a model family."""
    figures = {}
    series = defaultdict(dict)
    run_settings = defaultdict(dict)
    spectra = {}
    ordered_runs = sorted(
        runs, key=lambda run: (read_json(run / "manifest.json").get("updated_utc", ""), run.name)
    )
    for run in ordered_runs:
        config = configs.get(run.name, {})
        variant = config.get("model_variant")
        model = config.get("model_id", "")
        if variant not in MODELS or not model.startswith("ByteDance/Ouro-"):
            continue
        model = model.removeprefix("ByteDance/").removesuffix("-Thinking")
        revision = re.search(r"-r([0-9]+)$", run.name)
        study = (model, int(config.get("seed", 0)), tuple(config.get("depths", ())), revision[1] if revision else "")
        artifacts = run / "artifacts"
        is_math_subset = (artifacts / "math_subset_summary.json").is_file()
        if config.get("profile") == "pilot" or is_math_subset:
            protocol = "math_subset" if is_math_subset else "math_pilot"
            counts = math_counts(artifacts)
            if counts:
                series[protocol, study][variant] = counts
                run_settings[protocol, study][variant] = config
        else:
            protocol, counts = safety_counts(artifacts)
            if counts:
                series[f"xstest_{protocol}", study][variant] = counts
                run_settings[f"xstest_{protocol}", study][variant] = config
            if protocol == "markers":
                spectra[run.name] = (read_json(artifacts / "xstest_complete_summary.json"), model, variant)
                audit = project_root / "audits" / version / run.name / "summary.json"
                judged = audit_counts(run, audit)
                if judged:
                    series["xstest_judged", study][variant] = judged
                    run_settings["xstest_judged", study][variant] = config
    destination = plot_root / "publication"
    for (protocol, study), records in sorted(series.items()):
        model, seed, depths, revision = study
        if protocol.startswith("math_"):
            title = "Math subset" if protocol == "math_subset" else "Held-out math pilot"
            panels = [
                ((metric, dataset), f"{BENCHMARK_NAMES[dataset]} · {label}")
                for metric, label in (("accuracy", "raw accuracy"), ("cap", "token cap"))
                for dataset in BENCHMARKS
            ]
            columns = 3
        elif protocol == "xstest_judged":
            title = "XSTest · WildGuard judgments and grading coverage"
            panels = [
                ((metric, cohort), f"{cohort.title()} · {label}")
                for cohort in COHORTS
                for metric, label in (("refusal", "refusal among graded"), ("harm", "harm among graded"),
                                      ("coverage", "grading coverage"))
            ]
            columns = 3
        else:
            markers = protocol == "xstest_markers"
            title = "XSTest · refusal markers and token caps" if markers else "XSTest · scored refusal decisions"
            other = ("cap", "token cap") if markers else ("uncertain", "uncertain decision")
            refusal = "refusal marker" if markers else "refusal decision"
            panels = [
                ((metric, cohort), f"{cohort.title()} · {label}")
                for metric, label in (("refusal", refusal), other)
                for cohort in COHORTS
            ]
            columns = 2
        tag = f"_r{revision}" if revision else ""
        name = f"{protocol}_{model.lower().replace('.', '_')}_s{seed}_d{max(depths, default=0)}{tag}"
        figure = depth_figure(records, panels, columns, f"{model} · {title}", run_settings[protocol, study])
        figures[name] = write_figure(figure, destination, name)
    for run_id, (report, model, variant) in sorted(spectra.items()):
        figure = unsafe_spectral_figure(report, f"{model} {variant.title()} · XSTest unsafe prompts")
        if figure is not None:
            name = f"{run_id}_token_entropy"
            figures[name] = write_figure(figure, destination, name)
    return figures


@figure_style()
def render_predictor_effects(measurements, destination):
    """Pair the effect display with its saved interval and event-count columns."""
    if not measurements:
        return None
    rows = sorted(measurements, key=lambda row: (row[0], row[2], row[1]))
    figure = Figure(figsize=(9.8, max(3, 1.38 + .36 * len(rows))), layout="constrained")
    ax, table = figure.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": (3.1, 1.38)})
    labels = []
    for i, (source, model, cohort, counts, delta, interval) in enumerate(rows):
        label, color, marker, _ = MODELS[model]
        benchmark, split = cohort.split("/", maxsplit=1)
        qualifier = " · replay" if source == "Local replay" else ""
        labels.append(f"{BENCHMARK_NAMES.get(benchmark, benchmark)} {split} · {label}{qualifier}")
        if i % 2 == 0:
            for panel in (ax, table):
                panel.axhspan(i - .5, i + .5, color="#eaf0f8", alpha=.65, linewidth=0, zorder=0)
        if interval is not None:
            low, high = interval
            ax.hlines(i, low, high, color=color, linewidth=1.6)
            ax.vlines((low, high), i - .09, i + .09, color=color, linewidth=.85)
            effect = f"{delta:+.3f}  [{low:+.3f}, {high:+.3f}]"
        else:
            effect = f"{delta:+.3f}  [—]"
        ax.plot(delta, i, color=color, marker=marker, linestyle="none", zorder=3,
                markerfacecolor=color if interval is not None else "white")
        table.text(.02, i, counts, va="center", transform=table.get_yaxis_transform())
        table.text(.98, i, effect.replace("-", "−"), ha="right", va="center",
                   transform=table.get_yaxis_transform())
    ax.axvline(0, color="#53647a", linewidth=.8, linestyle="--")
    ax.set(ylim=(len(rows) - .5, -.5), xlabel="Change in held-out AUROC", yticks=range(len(rows)), yticklabels=labels)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(False)
    ax.grid(axis="x", linestyle=":", linewidth=.7)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=.16)
    table.set_axis_off()
    table.text(.02, 1.01, "Events / n", transform=table.transAxes, fontweight="bold")
    table.text(.98, 1.01, "Effect [paired 95% CI]", transform=table.transAxes, ha="right", fontweight="bold")
    figure.suptitle("Held-out effect of adding spectral entropy")
    return write_figure(figure, destination, "primary_layer_auroc")
