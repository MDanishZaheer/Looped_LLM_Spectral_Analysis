"""Annotated figures for the completed-outcome and within-prompt diagnostics."""

import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .style import annotate_heatmap, figure_style, save_figure


METRIC_LABELS = ("Normalized spectral entropy", "Effective rank per token")
DEPTHS = tuple(range(1, 9))
DPI = 260


def cell_heatmap(ax, values, rows, ylabel, norm, *, cmap="RdBu_r", hatch=None, decimals=None):
    image = ax.imshow(values, aspect="auto", origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
    ax.set(xticks=range(values.shape[1]), xticklabels=range(1, values.shape[1] + 1),
           yticks=range(len(rows)), yticklabels=rows, ylabel=ylabel, xlabel="Physical layer")
    ax.set_facecolor("#e7ebef")
    if hatch is not None:
        for row, column in zip(*np.nonzero(hatch), strict=True):
            ax.add_patch(Rectangle((column - .5, row - .5), 1, 1, fill=False, hatch="///",
                                   edgecolor="#475569", linewidth=0, alpha=.45))
    annotate_heatmap(ax, image)
    if decimals is not None:
        for label, value in zip(ax.texts, values[np.isfinite(values)], strict=True):
            label.set_text(f"{round(float(value), decimals) + 0.0:g}".replace("-", "−"))
    ax.invert_yaxis()
    return image


@figure_style()
def render_rq1(directory, dataset, result, gain_limit):
    counts = result["counts"]
    label = f"{dataset} | Ouro-1.4B Base | {counts['Favorable']} favorable, {counts['Adverse']} adverse"
    metrics = tuple(result["metrics"].values())
    auc_norm = TwoSlopeNorm(.5, vmin=0, vmax=1)
    figure = Figure(figsize=(22, 8.6), layout="constrained")
    axes = figure.subplots(2, 2)
    figure.suptitle(f"{label}\nCompleted-answer discrimination by layer and depth")
    for row, (name, grids) in enumerate(zip(METRIC_LABELS, metrics, strict=True)):
        for col, (field, title) in enumerate((
            ("raw_auroc", "Raw AUROC"),
            ("adjusted_auroc", f"Adjusted out-of-fold AUROC (baseline {result['baseline']:.3f})"),
        )):
            ax = axes[row, col]
            ax.set_title(f"{name} | {title}")
            image = cell_heatmap(ax, grids[field], DEPTHS, "Loop depth", auc_norm)
    figure.colorbar(image, ax=axes, shrink=.88, pad=.013, label="AUROC")
    save_figure(figure, directory / "rq1_auroc.png", dpi=DPI)

    for filename, field, scale, norm, subtitle, color_label in (
        ("rq1_adjusted_gain", "adjusted_gain", 100, TwoSlopeNorm(0, vmin=-gain_limit, vmax=gain_limit),
         "Out-of-fold gain over the length-adjusted baseline", "Change in AUROC (points)"),
        ("rq1_effect", "cliff_delta", 1, TwoSlopeNorm(0, vmin=-1, vmax=1),
         "Effect size by layer and depth | Hatching marks 95% intervals that include zero", "Cliff’s delta"),
    ):
        figure = Figure(figsize=(18, 7), layout="constrained")
        axes = figure.subplots(2, 1)
        figure.suptitle(f"{label}\n{subtitle}")
        for ax, name, grids in zip(axes, METRIC_LABELS, metrics, strict=True):
            ax.set_title(name)
            hatch = grids["cliff_ci_includes_zero"] if field == "cliff_delta" else None
            image = cell_heatmap(ax, grids[field] * scale, DEPTHS, "Loop depth", norm, hatch=hatch)
        figure.colorbar(image, ax=axes, shrink=.88, pad=.013, label=color_label)
        save_figure(figure, directory / f"{filename}.png", dpi=DPI)


@figure_style()
def render_ap(directory, dataset, result, gain_limit):
    counts = result["counts"]
    n_adverse = counts["Adverse"]
    n_answers = n_adverse + counts["Favorable"]
    label = f"{dataset} | Ouro-1.4B Base | Adverse prevalence {n_adverse}/{n_answers} = {result['prevalence']:.3f}"
    metric_grids = tuple(result["metrics"].values())
    figure = Figure(figsize=(22, 8.6), layout="constrained")
    axes = figure.subplots(2, 2)
    figure.suptitle(f"{label}\nOut-of-fold average precision | Colorbar line marks prevalence")
    limits = Normalize(vmin=0, vmax=1)
    for row, (name, grids) in enumerate(zip(METRIC_LABELS, metric_grids, strict=True)):
        for column, (field, heading) in enumerate((
            ("raw_ap", "Spectral metric alone"),
            ("adjusted_ap", "Spectral metric plus baseline covariates"),
        )):
            ax = axes[row, column]
            ax.set_title(f"{name} | {heading}")
            image = cell_heatmap(ax, grids[field], DEPTHS, "Loop depth", limits, cmap="YlGnBu")
    bar = figure.colorbar(image, ax=axes, shrink=.88, pad=.013, label="Average precision")
    bar.ax.axhline(result["prevalence"], color="#1f2937", linewidth=1.2)
    save_figure(figure, directory / "rq1_ap.png", dpi=DPI)

    figure = Figure(figsize=(18, 7), layout="constrained")
    axes = figure.subplots(2, 1)
    figure.suptitle(f"{label}\nOut-of-fold AP gain over the adjusted baseline (AP {result['baseline_ap']:.3f})")
    limit = max(gain_limit, 1e-6)
    norm = TwoSlopeNorm(0, vmin=-limit, vmax=limit)
    for ax, name, grids in zip(axes, METRIC_LABELS, metric_grids, strict=True):
        ax.set_title(name)
        image = cell_heatmap(ax, grids["ap_gain"], DEPTHS, "Loop depth", norm)
    figure.colorbar(image, ax=axes, shrink=.88, pad=.013, label="Change in average precision")
    save_figure(figure, directory / "rq1_ap_gain.png", dpi=DPI)


@figure_style()
def render_rq2(directory, dataset, result):
    label = f"{dataset} | Ouro-1.4B Base | Entropy change from two loops before the flip"
    old_counts = (f"Previous 1:1 analysis | {result['old_pairs']} pairs | "
                  f"Median/max length gap {result['old_median_gap']:g}/{result['old_max_gap']} tokens")
    case_title = f"Flip cases | n = {result['case_count']}"
    control_title = f"Stable controls | {result['control_count']} prompts, {result['control_windows']} windows"
    summary = result["summary"]
    depth_grids = {
        key: np.stack([row[key] if row is not None else np.full((2, 24), np.nan)
                       for row in result["depths"].values()])
        for key in ("case_median", "control_median")
    }
    individual = np.asarray([row[2] for row in result["individual"]])
    limit = max(
        max(np.nanmax(np.abs(grid)) for grid in depth_grids.values()),
        float(np.abs(summary["median_difference"]).max()),
        float(np.abs(individual).max()),
        .001,
    ) * 100
    norm = TwoSlopeNorm(0, vmin=-limit, vmax=limit)
    color_label = "Normalized entropy change (×100)"

    figure = Figure(figsize=(18, 8.7), layout="constrained")
    axes = figure.subplots(4, 1)
    figure.suptitle(f"{label}\n{old_counts}")
    labels = ("Before (−1)", "Flip")
    pooled_limit = max(float(np.abs(summary[key]).max()) for key in ("case_median", "control_median")) * 100
    pooled_norm = TwoSlopeNorm(0, vmin=-max(pooled_limit, .001), vmax=max(pooled_limit, .001))
    for ax, (title, key) in zip(axes[:2], ((case_title, "case_median"), (control_title, "control_median")), strict=True):
        ax.set_title(title)
        image = cell_heatmap(ax, 100 * summary[key], labels, "Relative loop", pooled_norm, decimals=2)
    figure.colorbar(image, ax=axes[:2], shrink=.86, pad=.012, label=color_label)
    difference = 100 * summary["median_difference"]
    diff_limit = max(float(np.abs(difference).max()), .001)
    axes[2].set_title("Difference in medians")
    image = cell_heatmap(axes[2], difference, labels, "Relative loop",
                         TwoSlopeNorm(0, vmin=-diff_limit, vmax=diff_limit), decimals=2)
    figure.colorbar(image, ax=axes[2], shrink=.86, pad=.012, label="Median difference (×100)")
    axes[3].set_title("Stable-control interquartile width")
    width = 100 * (summary["control_q75"] - summary["control_q25"])
    image = cell_heatmap(axes[3], width, labels, "Relative loop",
                         Normalize(vmin=0, vmax=max(float(width.max()), .001)), cmap="Blues", decimals=2)
    figure.colorbar(image, ax=axes[3], shrink=.86, pad=.012, label="IQR width (×100)")
    save_figure(figure, directory / "rq2_within_prompt.png", dpi=DPI)

    figure = Figure(figsize=(22, 8.8), layout="constrained")
    axes = figure.subplots(2, 2)
    figure.suptitle(f"{label}\nGrouped by flip depth | Gray cells have no eligible cases")
    for row, (key, title) in enumerate(zip(depth_grids, (case_title, control_title), strict=True)):
        for index, time in enumerate(("Preceding loop", "Flip loop")):
            ax = axes[row, index]
            ax.set_title(f"{title} | {time}")
            image = cell_heatmap(ax, 100 * depth_grids[key][:, index], DEPTHS, "Flip depth", norm, decimals=2)
    figure.colorbar(image, ax=axes, shrink=.85, pad=.012, label=color_label)
    save_figure(figure, directory / "rq2_by_target_depth.png", dpi=DPI)

    figure = Figure(figsize=(18, 11), layout="constrained")
    axes = figure.subplots(2, 1)
    figure.suptitle(f"{label}\n{case_title} | {old_counts}")
    rows = [f"{name} · D{depth}" for name, depth, _ in result["individual"]]
    for index, title in enumerate(("Preceding loop (−1)", "Flip loop (0)")):
        axes[index].set_title(title)
        image = cell_heatmap(axes[index], 100 * individual[:, index], rows, "Case and flip depth", norm, decimals=2)
    figure.colorbar(image, ax=axes, shrink=.88, pad=.014, label=color_label)
    save_figure(figure, directory / "rq2_individual_flips.png", dpi=DPI)
