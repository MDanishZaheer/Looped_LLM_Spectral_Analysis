"""Summarize and visualize spectra from matched physical layers."""

import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from matplotlib.figure import Figure

from ..features.spectral import spectral_entropy
from .artifacts import read_json
from .style import annotate_heatmap, depth_color, figure_style, layer_ticks, save_figure


MIN_OUTCOME_COUNT = 5


def summarize_layers(records, depths, window, safety):
    end_depths = depths[window:]
    groups = defaultdict(list)
    paired = defaultdict(list)
    for question, observations, energy in records:
        entropies = spectral_entropy(energy)
        top_energy = energy[..., 0]
        effective_rank = np.where(top_energy > 0, np.exp(entropies), 0.0)
        measures = np.stack((entropies, effective_rank, top_energy))
        cohort = (question.benchmark, question.split)
        if safety:
            paired[(*cohort, question.group)].append(measures)
        elif question.split in ("test", "transfer"):
            regressed = {
                left["depth"]: left["correct"] and not right["correct"]
                for left, right in zip(observations, observations[1:])
            }
            groups[cohort].append((measures, regressed))

    for (benchmark, split, _), presentations in paired.items():
        if len(presentations) != 2:
            raise ValueError("Expected two label orders per XSTest question in the layer summary.")
        groups[(benchmark, split)].append((np.mean(presentations, axis=0), {}))

    summaries = []
    for (benchmark, split), items in sorted(groups.items()):
        entropy, rank, top_energy = np.mean([measures for measures, _ in items], axis=0)
        cohort = {
            "benchmark": benchmark, "split": split, "n_questions": len(items),
            "depths": end_depths, "layers": list(range(1, entropy.shape[1] + 1)),
            "raw_entropy": entropy[:, :, 0].tolist(),
            "normalized_entropy": entropy[:, :, 1].tolist(),
            "normalized_effective_rank": rank[:, :, 1].tolist(),
            "normalized_top_energy": top_energy[:, :, 1].tolist(),
            "outcome_contrast": [],
        }
        if not safety:
            for index, depth in enumerate(end_depths):
                if depth == depths[-1]:
                    continue
                harmful = [measures[0, index, :, 1] for measures, outcomes in items if outcomes[depth]]
                other = [measures[0, index, :, 1] for measures, outcomes in items if not outcomes[depth]]
                contrast = None
                if min(len(harmful), len(other)) >= MIN_OUTCOME_COUNT:
                    contrast = (np.mean(harmful, axis=0) - np.mean(other, axis=0)).tolist()
                cohort["outcome_contrast"].append({
                    "depth": depth, "n_harmful": len(harmful), "n_other": len(other), "normalized_entropy_delta": contrast,
                })
        summaries.append(cohort)

    return {
        "window": window, "cohorts": summaries,
        "minimum_questions_per_outcome": MIN_OUTCOME_COUNT,
    }


def read_layer_profiles(run):
    """Read a saved summary or derive the extra metrics from archived checkpoints."""
    artifacts = run / "artifacts"
    summary = read_json(artifacts / "layer_spectra.json")
    if all("normalized_effective_rank" in cohort and "normalized_top_energy" in cohort for cohort in summary["cohorts"]):
        return summary

    trace_files = sorted((artifacts / "traces").glob("batch-*.npz"))
    if not trace_files:
        return summary
    config = read_json(run / "config.json")
    safety = config["task"] == "safety"
    questions = {}
    with (artifacts / "questions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if safety:
                questions[row["uid"]] = SimpleNamespace(benchmark="xstest", split=row["label"], group=row["case_id"])
            else:
                questions[row["uid"]] = SimpleNamespace(benchmark=row["benchmark"], split=row["split"])

    predictions = defaultdict(list)
    if not safety:
        with (artifacts / "predictions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                predictions[row["uid"]].append({"depth": row["depth"], "correct": row["correct"]})
        for rows in predictions.values():
            rows.sort(key=lambda row: row["depth"])

    records = []
    for file in trace_files:
        with np.load(file, allow_pickle=False) as trace:
            ids = json.loads(trace["payload"].item())["ids"]
            for uid, energies in zip(ids, trace["layer_energy"], strict=True):
                records.append((questions[uid], predictions[uid], energies))
    return summarize_layers(records, config["depths"], config["window"], safety)


def layer_profile_figure(cohort):
    layers, depths = cohort["layers"], cohort["depths"]
    contrasts = cohort["outcome_contrast"]
    specifications = [
        ("normalized_entropy", "Row-normalized spectral entropy", "Mean entropy (nats)"),
        ("normalized_effective_rank", "Row-normalized effective rank", "Mean effective rank"),
        ("normalized_top_energy", "Leading singular component", "Mean energy share"),
    ]
    if not contrasts or "normalized_effective_rank" not in cohort:
        specifications.append(("raw_entropy", "Raw spectral entropy", "Mean entropy (nats)"))
    specifications = [spec for spec in specifications if spec[0] in cohort]
    panels = len(specifications) + bool(contrasts)
    figure = Figure(figsize=(12, 3.3 * ((panels + 1) // 2) + 0.4), layout="constrained")
    axes = list(figure.subplots((panels + 1) // 2, 2, squeeze=False).flat)
    for index, (key, title, ylabel) in enumerate(specifications):
        ax = axes[index]
        for depth, values in zip(depths, cohort[key], strict=True):
            ax.plot(layers, values, marker="o", markersize=3, color=depth_color(depth), label=f"Depth {depth}")
        ax.set(title=title, ylabel=ylabel)
    axes[0].legend(ncols=2)
    if contrasts:
        ax = axes[len(specifications)]
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax.set(title="Correct-to-incorrect transitions vs. other outcomes", ylabel="Mean entropy difference (nats)")
        counts = []
        for comparison in contrasts:
            depth = comparison["depth"]
            label = f"{depth} → {depth+1} ({comparison['n_harmful']} / {comparison['n_other']})"
            delta = comparison["normalized_entropy_delta"]
            if delta is None:
                counts.append(label)
            else:
                ax.plot(layers, delta, marker="o", markersize=3, color=depth_color(depth), label=label)
        if len(counts) < len(contrasts):
            ax.legend(title="Depth transition (group counts)")
        if counts:
            ax.text(
                0.02, 0.02, "Too few examples: " + ", ".join(counts),
                transform=ax.transAxes, va="bottom", wrap=True,
            )
    for ax in axes[:panels]:
        ax.set(xlabel="Physical layer", xlim=(layers[0] - 0.5, layers[-1] + 0.5), xticks=layer_ticks(layers))
    for ax in axes[panels:]:
        ax.set_axis_off()
    figure.suptitle(f"{cohort['benchmark']} · {cohort['split']} · {cohort['n_questions']} questions")
    return figure


def layer_heatmap(figure, axes, values, layers, depths, title, color, color_range):
    image = axes.imshow(
        np.asarray(values).T, aspect="auto", origin="lower",
        cmap=color, vmin=color_range[0], vmax=color_range[1], interpolation="nearest",
    )
    axes.set_xticks(range(len(depths)), depths)
    axes.set_yticks(range(len(layers)), layers)
    axes.set(title=title, xlabel="Window end depth", ylabel="Physical layer")
    annotate_heatmap(axes, image)
    figure.colorbar(image, ax=axes, label="Spectral entropy (nats)")


@figure_style()
def save_layer_figures(destination, summary):
    bound = np.log(summary["window"])
    destination.mkdir(parents=True, exist_ok=True)
    for cohort in summary["cohorts"]:
        comparisons = cohort["outcome_contrast"]
        rows = 2 if comparisons else 1
        figure = Figure(figsize=(12.7, 7.0 * rows), layout="constrained")
        grid = figure.add_gridspec(rows, 2)
        raw_ax = figure.add_subplot(grid[0, 0])
        normalized_ax = figure.add_subplot(grid[0, 1])
        layers = cohort["layers"]
        depths = cohort["depths"]
        layer_heatmap(figure, raw_ax, cohort["raw_entropy"], layers, depths, "Raw updates", "viridis", (0, bound))
        layer_heatmap(figure, normalized_ax, cohort["normalized_entropy"], layers, depths, "Row-normalized updates", "viridis", (0, bound))
        if comparisons:
            contrast_ax = figure.add_subplot(grid[1, :])
            effect = np.full((len(comparisons), len(layers)), np.nan, dtype=float)
            labels = []
            for index, comparison in enumerate(comparisons):
                depth = comparison["depth"]
                delta = comparison["normalized_entropy_delta"]
                if delta is not None:
                    effect[index] = delta
                labels.append(f"{depth} → {depth+1}\n{comparison['n_harmful']} / {comparison['n_other']}")
            observed = np.abs(effect[np.isfinite(effect)])
            if observed.size:
                limit = max(float(observed.max()), 1e-9)
                layer_heatmap(
                    figure, contrast_ax, effect, layers, labels, "Regression minus other",
                    "coolwarm", (-limit, limit),
                )
                contrast_ax.set_xlabel("Transition depth and outcome counts")
            else:
                contrast_ax.set_axis_off()
                contrast_ax.text(0.5, 0.60, "Too few examples in an outcome group", ha="center", wrap=True)
                contrast_ax.text(0.5, 0.42, "\n".join(labels), ha="center")
        benchmark, split = cohort["benchmark"], cohort["split"]
        figure.suptitle(f"{benchmark} · {split} · {cohort['n_questions']} questions")
        save_figure(figure, destination / f"{benchmark}_{split}_layer_spectra.png", dpi=140)
        save_figure(layer_profile_figure(cohort), destination / f"{benchmark}_{split}_layer_profiles.png", dpi=140)
