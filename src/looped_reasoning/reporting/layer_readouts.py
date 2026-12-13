"""Sequential layer readouts and spectral maps with both axes labeled."""

import numpy as np
from matplotlib.figure import Figure

from .style import annotate_heatmap, depth_color, figure_style, layer_ticks, save_figure


def readout_heatmap(ax, values, layers, depths, title, color, bounds):
    # Valid windows end at the rightmost layers and depths of the common grid.
    rows, columns = np.shape(values)
    image = ax.imshow(np.asarray(values).T, origin="lower", interpolation="nearest", aspect="auto",
                      extent=(depths[-rows] - .5, depths[-1] + .5, layers[-columns] - .5, layers[-1] + .5),
                      cmap=color, vmin=bounds[0], vmax=bounds[1])
    ax.set(xticks=depths, yticks=layers, facecolor="#edf1f6",
           xlim=(depths[0] - .5, depths[-1] + .5), ylim=(layers[0] - .5, layers[-1] + .5),
           xlabel="Recurrent depth", ylabel="Physical layer")
    ax.set_title(title, loc="left", fontweight="bold")
    annotate_heatmap(ax, image)
    return image


def early_depth_spectra_figure(layers, depths, window, cohort):
    """Show early recurrence with comparable within-pass windows and its available recurrent histories."""
    within = cohort["cross_layer_spectra"][str(window)]
    two_updates = cohort["cross_depth_spectra"]["2"]
    figure = Figure(figsize=(10, 4.2), layout="constrained")
    layer_ax, depth_ax = figure.subplots(1, 2)

    layer_ends = layers[within["first_endpoint"] - 1:]
    within_values = np.asarray(within["mean_normalized_entropy"][:3])
    for depth, entropy, marker in zip(depths[:3], within_values, ("o", "s", "^"), strict=True):
        layer_ax.plot(layer_ends, entropy, marker=marker, markersize=3, color=depth_color(depth), label=f"Depth {depth}")
    layer_ax.set_title(f"A  Within-pass entropy ({window} layer updates)", loc="left", fontweight="bold")
    layer_ax.set_ylim(max(-.02, within_values.min() - .035), np.log(window) + .025)
    layer_ax.legend(frameon=False)

    # A nonzero single update has one energy component. Zero histories use zero entropy.
    # The first two-update window ends at depth 3.
    depth_ax.plot(layers, np.zeros(len(layers)), "--", color="C1", label="Depth 2 (one update)")
    depth_ax.plot(layers, np.asarray(two_updates["mean_normalized_entropy"])[:, 0],
                  "o-", color="C2", markersize=3, label="Depth 3 (two updates)")
    depth_ax.set_title("B  Across-pass entropy (available updates)", loc="left", fontweight="bold")
    depth_ax.set_ylim(-.02, np.log(2) * 1.05)
    depth_ax.legend(title="Depth 1 has no recurrent update", frameon=False)

    for ax in (layer_ax, depth_ax):
        ax.set(xlabel="Physical layer", ylabel="Row-normalized spectral entropy (nats)",
               xlim=(layers[0] - .5, layers[-1] + .5), xticks=layer_ticks(layers))
    figure.suptitle(f"{cohort['benchmark']} · {cohort['split']} · n = {cohort['n_prompts']} · Early recurrent depths")
    return figure


def layer_readout_figures(report):
    layers, depths = report["layers"], report["depths"]
    window = report["primary_window"]
    for cohort in report["cohorts"]:
        benchmark, split = cohort["benchmark"], cohort["split"]
        safety = report["score"] == "expected_label_margin"
        figure = Figure(figsize=(13.4, 16.2), layout="constrained")
        (score_ax, accuracy_ax), (layer_ax, depth_ax), (within_ax, across_ax) = figure.subplots(
            3, 2, height_ratios=(2.8, 6.2, 6.2)
        )
        accuracy = "correct_decision_rate" if safety else "mean_reference_token_accuracy"
        for depth, scores, correct in zip(depths, cohort["mean_score"], cohort[accuracy], strict=True):
            color = depth_color(depth)
            score_ax.plot(layers, scores, linewidth=1.35, color=color, label=str(depth))
            accuracy_ax.plot(layers, correct, linewidth=1.35, color=color)
        figure.legend(handles=score_ax.lines, title="Recurrent depth in panels A and B",
                      loc="outside lower center", ncols=len(depths), frameon=False)
        score_ax.set_title("A  Layer readout", loc="left", fontweight="bold")
        score_ax.set_ylabel("Expected label logit margin" if safety else "Mean reference token log-probability (nats)")
        accuracy_title = "Decision accuracy" if safety else "Reference token top-1 accuracy"
        accuracy_ax.set_title(f"B  {accuracy_title}", loc="left", fontweight="bold")
        accuracy_ax.set(ylabel="Fraction correct", ylim=(-.02, 1.02))
        for ax in (score_ax, accuracy_ax):
            ax.set_xticks(layer_ticks(layers))
            ax.set_xlabel("Physical layer")
        step, loop = (np.asarray(cohort[key]) for key in ("mean_layer_change", "mean_depth_change"))
        limit = max(float(np.max(np.abs(step))), float(np.max(np.abs(loop))), 1e-9)
        change_scale = (-limit, limit)
        change_map = readout_heatmap(layer_ax, step, layers, depths, "C  Change from previous layer", "RdBu", change_scale)
        readout_heatmap(depth_ax, loop, layers, depths, "D  Change from previous pass", "RdBu", change_scale)
        change_units = "Change in label logit margin" if safety else "Change in mean log-probability (nats)"
        figure.colorbar(change_map, ax=[layer_ax, depth_ax], label=change_units)
        within = cohort["cross_layer_spectra"][str(window)]["mean_normalized_entropy"]
        across = np.asarray(cohort["cross_depth_spectra"][str(window)]["mean_normalized_entropy"]).T
        entropy_scale = (0, np.log(window))
        entropy_map = readout_heatmap(within_ax, within, layers, depths, "E  Within-pass spectral entropy", "viridis", entropy_scale)
        readout_heatmap(across_ax, across, layers, depths, "F  Across-pass spectral entropy", "viridis", entropy_scale)
        figure.colorbar(entropy_map, ax=[within_ax, across_ax], label="Entropy of unit-normalized updates (nats)")
        title = f"{benchmark} · {split} · {cohort['n_prompts']} prompts"
        radius = cohort.get("simultaneous_change_radius95")
        if radius is not None:
            for ax, change in ((layer_ax, step), (depth_ax, loop)):
                rows, columns = np.nonzero(np.abs(change) > radius)
                x = np.asarray(depths[-change.shape[0]:])[rows] - .39
                y = np.asarray(layers[-change.shape[1]:])[columns] + .33
                ax.scatter(x, y, s=7, facecolors="white", edgecolors="#151515", linewidths=.65)
            title += "\nCorner dots mark changes whose simultaneous 95% bands exclude zero."
        figure.suptitle(title)
        yield f"{benchmark}_{split}_layer_readout.png", figure
        yield f"{benchmark}_{split}_early_layer_profiles.png", early_depth_spectra_figure(layers, depths, window, cohort)


@figure_style()
def save_layer_readout_figures(destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    for name, figure in layer_readout_figures(report):
        save_figure(figure, destination / name, dpi=140)
