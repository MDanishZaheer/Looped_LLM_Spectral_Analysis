"""Figures for the offline layer, flip and reference-depth comparisons."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .style import BASE_COLOR, THINKING_COLOR, annotate_heatmap, figure_style, save_figure


def heatmap(ax, figure, values, rows, row_label, color_label, *, limit=None):
    values = np.asarray(values)
    if limit is None:
        limit = max(float(np.abs(values).max()), 1e-9)
    image = ax.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
                      interpolation="nearest", origin="lower")
    ax.set(xticks=range(values.shape[1]), xticklabels=range(1, values.shape[1] + 1),
           yticks=range(len(rows)), yticklabels=rows, ylabel=row_label)
    annotate_heatmap(ax, image)
    ax.invert_yaxis()
    figure.colorbar(image, ax=ax, shrink=.86, pad=.015, label=color_label)


@figure_style()
def render_figures(report, destination):
    reference = report["reference_depth"]
    for dataset, entry in report["datasets"].items():
        stem = "xstest" if dataset == "XSTest" else "math"
        base = entry["models"]["base"]["states"]
        if base["differences"]:
            figure = Figure(figsize=(18, 6.9), layout="constrained")
            axes = figure.subplots(2, 1)
            figure.suptitle(f"{dataset} | Base | Completed answers")
            specs = (("length_normalized_entropy", "Normalized state entropy"),
                     ("rank_per_token", "Effective rank per token"))
            for ax, (key, title) in zip(axes, specs, strict=True):
                ax.set_title(title)
                heatmap(ax, figure, base["differences"][key], range(1, 9), "Loop depth", "Favorable − adverse")
            axes[-1].set_xlabel("Physical layer")
            save_figure(figure, destination / f"{stem}_outcome_heatmaps.png", dpi=160)

        models = entry["models"]
        aligned = [(name, model["alignment"]) for name, model in models.items() if model["alignment"]["pairs"]]
        if aligned:
            figure = Figure(figsize=(18, 2.15 * len(aligned) + .6), layout="constrained")
            axes = figure.subplots(len(aligned), 1, squeeze=False)
            figure.suptitle(f"{dataset} | Prompt entropy aligned to the first observed flip")
            limit = max(np.abs(np.asarray([result["median_difference"] for _, result in aligned])).max(), 1e-9)
            for ax, (model, result) in zip(axes[:, 0], aligned, strict=True):
                ax.set_title(f"{model.title()} | {len(result['pairs'])} matched pairs")
                heatmap(ax, figure, result["median_difference"], ("−2", "−1", "Flip"),
                        "Loops to flip", "Flip case − control", limit=limit)
            axes[-1, 0].set_xlabel("Physical layer")
            save_figure(figure, destination / f"{stem}_flip_alignment.png", dpi=160)

        shifts = {
            name: model["states"]["entropy_shift_from_depth4"]["Favorable"] for name, model in models.items()
        }
        state_counts = {name: model["states"]["groups"]["Favorable"] for name, model in models.items()}
        depths = range(reference + 1, 9)
        transitions = [f"{depth - 1}→{depth}" for depth in depths]
        for filename, metric, cohort, values, counts, row_labels, y_label in (
            ("entropy", "state", "favorable completed answers", shifts, state_counts, depths, "Loop depth"),
            ("update_entropy", "prompt-update", "prompts", entry["update_entropy_shift_from_depth4"],
             dict.fromkeys(models, entry["behavior"]["prompts"]), transitions, "Loop transition"),
        ):
            figure = Figure(figsize=(18, 5), layout="constrained")
            axes = figure.subplots(2, 1)
            figure.suptitle(f"{dataset} | Normalized {metric} entropy relative to depth {reference}")
            limit = max(np.abs(np.asarray(list(values.values()))).max(), 1e-9)
            for ax, (name, grid) in zip(axes, values.items(), strict=True):
                ax.set_title(f"{name.title()} | {counts[name]} {cohort}")
                heatmap(ax, figure, grid, row_labels, y_label,
                        f"Entropy change from depth {reference}", limit=limit)
            axes[-1].set_xlabel("Physical layer")
            save_figure(figure, destination / f"{stem}_{filename}_vs_depth4.png", dpi=160)

    figure = Figure(figsize=(10.2, 6.4), layout="constrained")
    axes = figure.subplots(2, 2)
    for index, (dataset, entry) in enumerate(report["datasets"].items()):
        ax, change_ax = axes[:, index]
        result = entry["behavior"]
        shared = np.asarray(result["shared_graded"])
        ax.axvspan(reference + .5, 8.25, color="#dbe7f1", alpha=.55, zorder=0)
        for (model, values), color, marker in zip(
            result["models"].items(), (BASE_COLOR, THINKING_COLOR), ("o", "s"), strict=True,
        ):
            counts = np.asarray(values["shared_failures"])
            rate = np.divide(counts, shared, out=np.full(len(shared), np.nan), where=shared > 0)
            ax.plot(range(1, 9), rate, color=color, marker=marker, label=model.title())
            pairs = values["vs_depth4"]
            changes = [(row["bad_at_target"] - row["bad_at_4"]) / row["n"] if row["n"] else np.nan
                       for row in pairs]
            change_ax.plot([row["depth"] for row in pairs], changes, color=color, marker=marker)
        ax.set(title=dataset, xlabel="Loop depth", ylabel="Failure among jointly graded prompts",
               xticks=range(1, 9), xlim=(.75, 8.25))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.legend()
        change_ax.axhline(0, color="#596579", linewidth=.8)
        change_ax.set(xlabel="Loop depth", ylabel=f"Failure change from depth {reference} (pp)",
                      xticks=range(reference + 1, 9))
        change_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, symbol=""))
    save_figure(figure, destination / "behavior_vs_depth4.png", dpi=180)
