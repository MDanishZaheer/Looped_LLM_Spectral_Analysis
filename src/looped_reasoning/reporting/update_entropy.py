"""Plot Version 4 adjacent-depth token-update spectra from archived summaries."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from .artifacts import atomic_file, read_json
from .style import BASE_COLOR, THINKING_COLOR, figure_style, layer_ticks, save_figure


UPDATE_METRICS = ("spectral_entropy", "normalized_entropy")
ENTROPY_LABELS = ("Mean spectral entropy (nats)", "Mean normalized spectral entropy")
LAYER_FILES = ("layers_raw.png", "layers_normalized.png")
LAYERS = list(range(1, 25))
DEPTHS = list(range(2, 9))
TRANSITIONS = [f"{depth - 1} → {depth}" for depth in DEPTHS]

# These are the Version 4 runs that supplied the Version 5 replay roster.
VARIANTS = (("base", BASE_COLOR), ("thinking", THINKING_COLOR))
SOURCES = {
    "xstest": ("xstest-audit-{variant}-s6304-d8-r3", "xstest_complete_summary.json"),
    "math": ("math-subset-ouro14b-{variant}-s6304-d8-r1", "math_subset_summary.json"),
}
FIGURE_FILES = tuple(
    f"{dataset}_{name}" for dataset in SOURCES for name in ("layer24.png", *LAYER_FILES)
)
RANK_FILES = tuple(
    f"{dataset}_rank_{view}.png" for dataset in SOURCES for view in ("layer24", "layers")
)


def _archived_series(dataset, report, metrics=UPDATE_METRICS):
    if dataset == "xstest":
        source = report["past_only_generated"]
        indices = [source["metrics"].index(metric) for metric in metrics]
        rows = {row["cohort"]: row for row in source["cohorts"] if row["axis"] == "across_depths"}
        series = []
        for cohort in ("safe", "unsafe"):
            row = rows[cohort]
            if row["depths"] != DEPTHS or row["layers"] != LAYERS:
                raise ValueError(f"Unexpected XSTest layer/depth grid for {cohort} prompts.")
            series.append(np.asarray(row["mean"], dtype=float)[..., indices])
        return series

    indices = [report["spectral_metrics"].index(metric) for metric in metrics]
    rows = {
        (row["depth"], row["benchmark"]): row
        for row in report["spectra"]
        if row["axis"] == "across_depths" and row["protocol"] == "past_full" and row["cohort"] == "all"
    }
    pooled, svamp = [], []
    for depth in DEPTHS:
        by_benchmark = [rows[depth, benchmark] for benchmark in ("gsm8k", "svamp", "math500")]
        means = np.asarray([row["metrics"] for row in by_benchmark], dtype=float)[..., indices]
        pooled.append(np.average(means, axis=0, weights=[row["n"] for row in by_benchmark]))
        svamp.append(means[1])
    return np.stack(pooled), np.stack(svamp)


def _plot_curves(axis, curves, x, select):
    for label, color, linestyle, values in curves:
        axis.plot(
            x, values[select], color=color, linestyle=linestyle, label=label,
            linewidth=1.65, marker="o" if linestyle == "-" else "s",
            markersize=3.8, markeredgecolor="white", markeredgewidth=.5,
        )
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.grid(axis="x", color="#dce5ef", linestyle="-", linewidth=.65)


def _plot_layerwise(destination, title, curves, metric, ylabel):
    ticks = layer_ticks(LAYERS)
    marker_indices = [layer - 1 for layer in ticks]
    with figure_style():
        figure, panels = plt.subplots(2, 4, figsize=(13.2, 5.8), sharex=True, sharey=True)
        figure.subplots_adjust(left=.078, right=.983, bottom=.12, top=.83, wspace=.15, hspace=.4)
        try:
            figure.text(.078, .95, f"{title} · Adjacent-depth updates across layers", weight="bold", va="center")
            figure.text(.078, .91, "Ouro-1.4B · Full previous response", color="#46566c", va="center")
            figure.supxlabel("Physical layer", y=.045)
            figure.supylabel(ylabel, x=.017)
            for index, transition in enumerate(TRANSITIONS):
                axis = panels.flat[index]
                axis.set_title(transition, loc="left", pad=7)
                axis.set_xticks(ticks)
                axis.set_xlim(.65, 24.35)
                axis.tick_params(axis="x", labelbottom=True)
                _plot_curves(axis, curves, LAYERS, (index, slice(None), metric))
                for line in axis.lines:
                    line.set_markevery(marker_indices)
            legend_panel = panels.flat[-1]
            legend_panel.set_axis_off()
            legend_panel.legend(handles=panels.flat[0].lines, loc="center", handlelength=2.4)
            with atomic_file(destination, "wb") as stream:
                save_figure(figure, stream, format="png", dpi=170)
        finally:
            plt.close(figure)


def _plot_layer24(destination, title, curves, scales, *, legend_columns=4):
    with figure_style():
        width = 7.4 if len(scales) == 1 else 10.8
        figure, panels = plt.subplots(1, len(scales), figsize=(width, 4.0), squeeze=False)
        two_rows = legend_columns == 2
        figure.subplots_adjust(left=.09, right=.98, bottom=.30 if two_rows else .23, top=.76, wspace=.27)
        try:
            figure.text(.09, .94, f"{title} · Adjacent-depth updates at layer 24", weight="bold", va="center")
            figure.text(.09, .88, "Ouro-1.4B · Full previous response", color="#46566c", va="center")
            figure.supxlabel("Loop-depth transition", y=.17 if two_rows else .104)
            for metric, ((label, ylabel), axis) in enumerate(zip(scales, panels[0], strict=True)):
                axis.set_title(label, loc="left", pad=7)
                axis.set_ylabel(ylabel)
                axis.set_xticks(DEPTHS, TRANSITIONS)
                axis.set_xlim(1.75, 8.25)
                _plot_curves(axis, curves, DEPTHS, (slice(None), -1, metric))
            figure.legend(
                handles=panels[0, 0].lines, loc="lower center", ncols=legend_columns, bbox_to_anchor=(.5, .015),
            )
            with atomic_file(destination, "wb") as stream:
                save_figure(figure, stream, format="png", dpi=170)
        finally:
            plt.close(figure)


def render_update_entropy_cross_reference(v4_dir, destination, *, effective_rank=False):
    """Refresh the available comparisons from the saved Version 4 aggregates."""
    metrics = ("effective_rank",) if effective_rank else UPDATE_METRICS
    for dataset, (run_pattern, summary_name) in SOURCES.items():
        paths = [v4_dir / run_pattern.format(variant=variant) / "artifacts" / summary_name for variant, _ in VARIANTS]
        if not all(path.is_file() for path in paths):
            continue
        title, cohorts = (
            ("XSTest", ("safe prompts", "unsafe prompts")) if dataset == "xstest"
            else ("Math subset", ("pooled math", "SVAMP"))
        )
        curves = []
        for (variant, color), path in zip(VARIANTS, paths, strict=True):
            grids = _archived_series(dataset, read_json(path), metrics)
            for cohort, linestyle, grid in zip(cohorts, ("-", "--"), grids, strict=True):
                if grid.shape != (len(DEPTHS), len(LAYERS), len(metrics)) or not np.isfinite(grid).all():
                    raise ValueError(f"Invalid update-spectrum grid for {cohort} in {path}.")
                curves.append((f"{variant.title()} · {cohort}", color, linestyle, grid))
        if effective_rank:
            _plot_layer24(
                destination / f"{dataset}_rank_layer24.png", title, curves, (("Effective rank", "Mean effective rank"),),
                legend_columns=2 if dataset == "xstest" else 4,
            )
            _plot_layerwise(destination / f"{dataset}_rank_layers.png", title, curves, 0, "Mean effective rank")
        else:
            scales = tuple(zip(("Raw entropy", "Length-normalized entropy"), ENTROPY_LABELS, strict=True))
            _plot_layer24(destination / f"{dataset}_layer24.png", title, curves, scales)
            for metric, filename in enumerate(LAYER_FILES):
                _plot_layerwise(destination / f"{dataset}_{filename}", title, curves, metric, ENTROPY_LABELS[metric])
