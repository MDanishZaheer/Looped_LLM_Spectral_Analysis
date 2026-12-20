"""Aggregate token update spectra and rebuild Version 4 figures on CPU."""

from collections import defaultdict

import numpy as np

from ..features.token_spectral import POSITION_BINS, SUMMARY_METRICS, prompt_summaries, state_subspace_similarity
from ..inference.token_spectral import AXES, UPDATE_AXES
from .style import annotate_heatmap, depth_color, figure_style


def summarize_token_batches(batches, roster, config):
    groups = defaultdict(lambda: defaultdict(list))
    geometry = defaultdict(lambda: defaultdict(list))
    for batch, path in batches:
        with np.load(path, allow_pickle=False) as payload:
            offsets = payload["offsets"]
            values = {axis: payload[axis] for axis in AXES}
            cka = {axis: payload[f"cka_{axis}"] for axis in UPDATE_AXES}
        for index, (uid, start, stop) in enumerate(zip(batch, offsets[:-1], offsets[1:], strict=True)):
            row = roster[uid]
            for axis, array in values.items():
                summary = prompt_summaries(array[..., start:stop])
                groups[(row["benchmark"], row["cohort"], axis)][row["group"]].append(summary)
            for axis, angles in state_subspace_similarity(values["states"][..., start:stop]).items():
                scores = np.concatenate((cka[axis][..., index, None], angles), axis=-1)
                geometry[(row["benchmark"], row["cohort"], axis)][row["group"]].append(scores)

    rng = np.random.default_rng(config["seed"])
    repeats = config["bootstrap_repeats"]
    cohorts = []
    metrics = []
    for (benchmark, cohort, axis), prompts in sorted(groups.items()):
        # Average both XSTest label orders within a case before resampling cases.
        values = np.stack([np.mean([item[0] for item in entries], axis=0) for entries in prompts.values()])
        positional = np.stack([np.mean([item[1] for item in entries], axis=0) for entries in prompts.values()])
        n = len(values)
        mean = values.mean(axis=0)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
        boot = (counts / n) @ values.reshape(n, -1)
        bounds = np.quantile(boot, [0.025, 0.975], axis=0).reshape(2, *mean.shape)
        axis_depths = config["depths"][1:] if axis == "across_depths" else config["depths"]
        start_layer = 2 if axis == "within_depth" else 1
        layers = list(range(start_layer, config["physical_layers"] + 1))
        report = {
            "benchmark": benchmark, "cohort": cohort, "axis": axis, "n": n, "depths": axis_depths,
            "layers": layers, "mean": mean.tolist(), "ci95": bounds.tolist(),
            "position_profiles": positional.mean(axis=0).tolist(),
        }
        if axis in UPDATE_AXES:
            samples = np.stack([mean_defined(entries) for entries in geometry[benchmark, cohort, axis].values()])
            means = mean_defined(samples)
            report["state_geometry"] = {
                "measures": ["cka", "principal_angle_1", "principal_angle_2", "principal_angle_3", "subspace_overlap"],
                "means": np.where(np.isfinite(means), means.astype(object), None).tolist(),
                "n": np.isfinite(samples).sum(axis=0).tolist(),
            }
        cohorts.append(report)
        for depth, result in zip(axis_depths, mean[:, -1], strict=True):
            for name, value in zip(SUMMARY_METRICS, result, strict=True):
                metrics.append({
                    "benchmark": benchmark, "split": cohort, "protocol": "token_updates",
                    "name": name, "method": axis, "depth": depth, "value": float(value), "n": n,
                })
    return {"schema_version": 1, "metrics": list(SUMMARY_METRICS), "position_bins": POSITION_BINS,
            "cohorts": cohorts}, {"schema_version": 1, "metrics": metrics}


def mean_defined(values):
    values = np.asarray(values)
    counts = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values, axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0)


def token_spectral_figures(summary, model):
    with figure_style():
        yield from _token_spectral_figures(summary, model)


def _token_spectral_figures(summary, model):
    from matplotlib.figure import Figure

    entropy = summary["metrics"].index("normalized_entropy")
    leading = summary["metrics"].index("leading_share")
    for cohort in summary["cohorts"]:
        data = np.asarray(cohort["mean"])
        depths, layers = cohort["depths"], cohort["layers"]
        axis = {"across_depths": "Across loop depths", "within_depth": "Within each loop depth",
                "states": "Centered token-state covariance"}[cohort["axis"]]
        heading = f"{model.title()} · {cohort['benchmark']} · {cohort['cohort']} · {axis} · n={cohort['n']}"
        figure = Figure(figsize=(14, 6.7), constrained_layout=True)
        axes = figure.subplots(2, 1)
        figure.suptitle(heading)
        for ax, index, title in zip(axes, (entropy, leading), ("Normalized spectral entropy", "Leading energy share"), strict=True):
            image = ax.imshow(data[..., index], origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
                              extent=(layers[0] - .5, layers[-1] + .5, .5, len(depths) + .5))
            ax.set(xticks=layers, yticks=np.arange(1, len(depths) + 1), yticklabels=depths,
                   ylabel="Destination depth", title=title)
            annotate_heatmap(ax, image)
            figure.colorbar(image, ax=ax, shrink=.9)
        axes[-1].set_xlabel("Destination physical layer")
        stem = f"{cohort['benchmark']}_{cohort['cohort']}_{cohort['axis']}"
        yield f"{stem}_spectrum", figure

        position_data = np.asarray(cohort["position_profiles"])[:, -1]
        positions = (np.arange(summary["position_bins"]) + .5) / summary["position_bins"]
        figure = Figure(figsize=(10, 3.8), constrained_layout=True)
        axes = figure.subplots(1, 2, sharex=True)
        figure.suptitle(f"{heading} · layer {layers[-1]}")
        energy_label = "Token variance share" if cohort["axis"] == "states" else "Token update energy share"
        for index, (ax, label) in enumerate(zip(axes, (energy_label, "Leading token loading"), strict=True)):
            for depth, values in zip(depths, position_data[:, index], strict=True):
                ax.plot(positions, values, marker="o", color=depth_color(depth), label=f"Depth {depth}")
            ax.set(xlabel="Relative prompt position", ylabel=label)
        axes[1].legend(ncols=2)
        yield f"{stem}_positions", figure


def token_outcome_figures(report, model):
    """Mark unsupported depths and plot differences against matched stable prompts."""
    from matplotlib.figure import Figure

    layers = report["physical_layers"]
    bins = report["position_bins"]
    with figure_style():
        for cohort in report["cohorts"]:
            rows = cohort["transitions"]
            if not any(row["matched"] for row in rows):
                continue
            entropy = np.full((len(rows), layers), np.nan)
            position = np.full((len(rows), 2, bins), np.nan)
            for index, row in enumerate(rows):
                if row["matched"]:
                    entropy[index] = row["entropy_difference"]
                    position[index] = np.asarray(row["position_difference"])[-1]
            depths = [row["depth"] for row in rows]
            labels = [f"{row['depth']} ({row['matched']})" for row in rows]
            figure = Figure(figsize=(16, 7), constrained_layout=True)
            grid = figure.add_gridspec(2, 2, width_ratios=(1.35, 1))
            axes = (figure.add_subplot(grid[:, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, 1]))
            event = cohort["event"].replace("_", " ")
            figure.suptitle(f"{model.title()} · {cohort['benchmark']} · {cohort['cohort']} · {event} vs stable")
            images = ((entropy, "Entropy difference by layer", "Physical layer"),
                      (position[:, 0], "Token update energy share difference · final layer", "Relative position bin"),
                      (position[:, 1], "Leading loading difference · final layer", "Relative position bin"))
            for ax, (data, title, xlabel) in zip(axes, images, strict=True):
                span = max(np.nanmax(np.abs(data)), 1e-6)
                xs = np.arange(1, data.shape[-1] + 1)
                heatmap = ax.imshow(np.ma.masked_invalid(data), cmap="RdBu_r", vmin=-span, vmax=span, origin="lower",
                                   aspect="auto", extent=(.5, xs[-1] + .5, depths[0] - .5, depths[-1] + .5))
                ax.set(xticks=xs, yticks=depths, yticklabels=labels, xlabel=xlabel, ylabel="Depth (matched)", title=title)
                annotate_heatmap(ax, heatmap)
                figure.colorbar(heatmap, ax=ax, shrink=.85)
            yield f"behavior_{cohort['benchmark']}_{cohort['cohort']}_{cohort['event']}", figure
