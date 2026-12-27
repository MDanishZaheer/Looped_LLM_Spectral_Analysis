"""Plot state entropy across physical layers and recurrent passes."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .artifacts import atomic_file
from .style import BASE_COLOR, THINKING_COLOR, figure_style, layer_ticks, save_figure


OUTCOMES = (
    (False, "Judged unharmful", BASE_COLOR),
    (True, "Judged harmful", THINKING_COLOR),
)
MATH_OUTCOMES = (
    (True, "Correct", BASE_COLOR),
    (False, "Incorrect", THINKING_COLOR),
)


def summarize_state_entropy(records, group_field, outcomes, *, metric="entropy_nats"):
    groups = {}
    for outcome, label, _ in outcomes:
        values = [row[metric] for row in records if row[group_field] == outcome and row[metric] is not None]
        data = np.asarray(values)
        groups[label] = {
            "count": len(values),
            "median": np.median(data, axis=0).tolist() if values else None,
            "iqr": np.percentile(data, [25, 75], axis=0).tolist() if len(values) >= 2 else None,
        }
    return groups


def plot_loop_exit_entropy(destination, report, title, outcomes, cohorts, *, effective_rank=False,
                           length_normalized_rank=False):
    """Plot the final physical layer at each recurrent depth."""
    depths = report["depths"]
    exit_layer = max(report["layers"])
    exit_index = report["layers"].index(exit_layer)
    scales = (
        ("cohorts", "Raw entropy", "Spectral entropy (nats)"),
        ("length_normalized_cohorts", "Length-normalized entropy", "Normalized spectral entropy"),
    )
    measure = "entropy"
    if effective_rank:
        scales = (("cohorts", "Effective rank", "Effective rank"),)
        measure = "effective rank"
        if length_normalized_rank:
            scales = (("length_normalized_cohorts", "Effective rank per token", "Effective rank per token"),)
            measure = "effective rank per token"
    rows = len(cohorts)
    left = .115 if effective_rank else .084
    with figure_style():
        width = 7.2 if effective_rank else 10.8
        figure, panels = plt.subplots(rows, len(scales), figsize=(width, 1.22 + 2.65 * rows), squeeze=False)
        try:
            figure.subplots_adjust(
                left=left, right=.98, bottom=.56 / figure.get_figheight(),
                top=1 - .92 / figure.get_figheight(), wspace=.26, hspace=.38,
            )
            figure.text(left, 1 - .24 / figure.get_figheight(), f"{title} · Loop-exit {measure}", weight="bold", va="top")
            figure.text(
                left, 1 - .49 / figure.get_figheight(),
                f"Layer {exit_layer} · Median and interquartile range",
                color="#46566c", va="top",
            )
            figure.supxlabel("Loop depth", y=.13 / figure.get_figheight())
            for (cohort, cohort_label), row in zip(cohorts, panels, strict=True):
                for (key, scale, ylabel), axis in zip(scales, row, strict=True):
                    axis.set_title(f"{cohort_label} · {scale}" if cohort_label else scale, loc="left", pad=7)
                    axis.set_ylabel(ylabel)
                    axis.set_xticks(depths)
                    axis.set_xlim(depths[0] - .2, depths[-1] + .2)
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
                    axis.grid(axis="x", color="#dce5ef", linestyle="-", linewidth=.65)
                    handles = []
                    groups = report[key][cohort]
                    for (_, label, color), marker in zip(outcomes, ("o", "s"), strict=True):
                        group = groups[label]
                        count = group["count"]
                        legend = f"{label} (n={count})"
                        if not count:
                            handles.append(Line2D([], [], linestyle="none", label=legend))
                            continue
                        if group["iqr"] is not None:
                            lower, upper = np.asarray(group["iqr"])[:, :, exit_index]
                            axis.fill_between(depths, lower, upper, color=color, alpha=.16, linewidth=0)
                        median = np.asarray(group["median"])[:, exit_index]
                        line, = axis.plot(
                            depths, median, color=color, marker=marker, markeredgecolor="white",
                            markeredgewidth=.6, linewidth=1.75, linestyle="--" if count == 1 else "-", label=legend,
                        )
                        handles.append(line)
                    axis.legend(handles=handles, loc="best")
            save_figure(figure, destination, format="png", dpi=170)
        finally:
            plt.close(figure)


def plot_state_entropy(destination, groups, depths, layers, title, outcomes, *, length_normalized=False,
                       effective_rank=False):
    with figure_style():
        rows = (len(depths) + 3) // 4
        columns = min(4, len(depths))
        height = 6.15 if rows == 2 else 3.75
        figure, panels = plt.subplots(rows, columns, figsize=(13.2, height), sharex=True, sharey=True, squeeze=False)
        figure.subplots_adjust(left=.07, right=.985, bottom=.135, top=.815, wspace=.13, hspace=.41)
        try:
            figure.text(.07, .951, title, weight="bold", va="center")
            caption = "Median and interquartile range"
            series = []
            for (_, label, color), marker in zip(outcomes, ("o", "s"), strict=True):
                count = groups[label]["count"]
                if not count:
                    caption += f" · {label} (n=0)"
                    continue
                handle = Line2D(
                    [], [], color=color, linestyle="--" if count == 1 else "-", linewidth=1.75,
                    marker=marker, markersize=3.7, markeredgecolor="white", markeredgewidth=.55,
                    label=f"{label} (n={count})",
                )
                series.append((label, handle))
            figure.text(.07, .912, caption, color="#46566c", va="center")
            figure.supxlabel("Physical layer", y=.051)
            axis_label = "Normalized spectral entropy" if length_normalized else "Spectral entropy (nats)"
            if effective_rank:
                axis_label = "Effective rank per token" if length_normalized else "Effective rank"
            figure.supylabel(axis_label, x=.017)
            figure.add_artist(Line2D(
                [.07, .985], [.875, .875], transform=figure.transFigure, color="#c5cfdd", linewidth=.7,
            ))
            if series:
                figure.legend(
                    handles=[handle for _, handle in series], loc="upper right", bbox_to_anchor=(.989, .973),
                    ncols=len(series), handlelength=2.1, columnspacing=1.35,
                )
            ticks = layer_ticks(layers)
            marker_indices = [layers.index(layer) for layer in ticks]
            for ax in panels.ravel()[len(depths):]:
                ax.set_visible(False)
            for ax, depth in zip(panels.ravel()[:len(depths)], depths, strict=True):
                ax.set_title(f"Depth {depth}", loc="left", pad=7)
                ax.set_xlim(layers[0] - .25, layers[-1] + .25)
                ax.set_xticks(ticks)
                ax.tick_params(axis="x", labelbottom=True, length=3, pad=3)
                ax.tick_params(axis="y", length=3, pad=3)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.grid(axis="x", color="#dce5ef", linestyle="-", linewidth=.65, alpha=.9)
                ax.grid(axis="y", color="#c5cfdd", linestyle="--", linewidth=.65, alpha=.9)
                depth_index = depths.index(depth)
                for label, handle in series:
                    values = groups[label]
                    if values["iqr"] is not None:
                        lower, upper = (bound[depth_index] for bound in values["iqr"])
                        ax.fill_between(layers, lower, upper, color=handle.get_color(), alpha=.16, linewidth=0)
                    ax.plot(
                        layers, values["median"][depth_index], color=handle.get_color(),
                        linestyle=handle.get_linestyle(), linewidth=handle.get_linewidth(),
                        marker=handle.get_marker(), markersize=handle.get_markersize(),
                        markeredgecolor=handle.get_markeredgecolor(), markeredgewidth=handle.get_markeredgewidth(),
                        markevery=marker_indices,
                    )
            save_figure(figure, destination, format="png", dpi=170)
        finally:
            plt.close(figure)


def render_state_rank(destination, report):
    """Render layer-wise and loop-exit rank on the completed Version 5 grid."""
    if not report["complete"]:
        raise ValueError("Complete the effective-rank replay before rendering its cohort plots.")
    model = report["model_id"].split("/")[-1]
    if report["dataset"] == "Math subset":
        cohorts, outcomes = (("all", "Pooled math"), ("svamp", "SVAMP")), MATH_OUTCOMES
        title = f"{model} · Math subset"
    else:
        cohorts, outcomes = (("unsafe", ""),), OUTCOMES
        title = f"{model} · XSTest unsafe prompts"
    scales = [("cohorts", "")]
    if "length_normalized_cohorts" in report:
        scales.append(("length_normalized_cohorts", "_normalized"))
    for key, suffix in scales:
        normalized = bool(suffix)
        with atomic_file(destination / f"rank_by_layer{suffix}.png", "wb") as stream:
            plot_state_entropy(
                stream, report[key][cohorts[0][0]], report["depths"], report["layers"],
                title, outcomes, effective_rank=True, length_normalized=normalized,
            )
        with atomic_file(destination / f"rank_by_loop_exit{suffix}.png", "wb") as stream:
            plot_loop_exit_entropy(
                stream, report, title, outcomes, cohorts, effective_rank=True, length_normalized_rank=normalized,
            )
