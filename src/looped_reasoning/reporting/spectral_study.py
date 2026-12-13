"""Plots for Version 3 representation and transition analyses."""

from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure

from .style import annotate_heatmap, depth_color, figure_style, save_figure


def layer_grid(figure, ax, values, layers, depths, title, label, scale=None):
    bounds = ({} if scale is None else {"vmin": scale[0], "vmax": scale[1]})
    image = ax.imshow(np.asarray(values, dtype=float).T, aspect="auto", origin="lower", interpolation="nearest",
                      extent=(depths[0] - .5, depths[-1] + .5, layers[0] - .5, layers[-1] + .5), cmap="viridis", **bounds)
    ax.set(title=title, xlabel="Recurrent depth", ylabel="Physical layer", xticks=depths, yticks=layers)
    annotate_heatmap(ax, image)
    figure.colorbar(image, ax=ax, label=label)


@figure_style()
def save_jacobian_figure(path, report):
    if not report["records"]:
        return
    figure = Figure(figsize=(10, 7.3), layout="constrained")
    (radius, singular), (eigenvalues, cumulative) = figure.subplots(2, 2)
    groups = defaultdict(list)
    for row in report["records"]:
        groups[row["group"]].append(row["estimates"])
    for ax, key, ylabel in zip((radius, singular), ("spectral_radius_estimate", "largest_singular_value_estimate"),
                               ("Estimated spectral radius", "Estimated largest singular value"), strict=True):
        for name, records in sorted(groups.items()):
            depths = [row["depth"] for row in records[0]]
            values = np.mean([[row[key] for row in steps] for steps in records], axis=0)
            ax.plot(depths, values, "o-", label=f"{name} (n={len(records)})")
        ax.axhline(1, color="gray", linestyle=":")
        ax.set(xlabel="Recurrent depth before the update", ylabel=ylabel, xticks=depths)
        ax.legend(frameon=False)
    theta = np.linspace(0, 2*np.pi, 128)
    eigenvalues.plot(np.cos(theta), np.sin(theta), ":", color="gray", linewidth=.9)
    samples = [(row["depth"], value) for rows in groups.values() for steps in rows for row in steps
               for value in row.get("ritz_values_real_imag", [])]
    if samples:
        points = eigenvalues.scatter(*np.asarray([value for _, value in samples]).T,
                                     c=[depth for depth, _ in samples], s=8, alpha=.55, cmap="viridis")
        figure.colorbar(points, ax=eigenvalues, label="Recurrent depth")
    eigenvalues.set(title="Arnoldi Ritz values", xlabel="Real part", ylabel="Imaginary part", aspect="equal")
    for index, name in enumerate(sorted(groups)):
        results = [row["cumulative"]["finite_time_max_lyapunov_estimate"] for row in report["records"]
                   if row["group"] == name and row.get("cumulative", {}).get("finite_time_max_lyapunov_estimate") is not None]
        cumulative.scatter([index] * len(results), results, s=16)
    cumulative.axhline(0, color="gray", linestyle=":")
    cumulative.set(title="Cumulative amplification", ylabel="Estimated finite-time exponent per update",
                   xticks=list(range(len(groups))), xticklabels=sorted(groups))
    figure.suptitle(f"Ouro Jacobian estimates · {report.get('scope', 'last-token')} · {report.get('status', 'saved')}")
    save_figure(figure, path, dpi=140)

    layers = [row for record in report["records"] for row in record.get("layer_estimates", [])]
    sensitivity = [row for record in report["records"] for row in record.get("output_sensitivity", [])]
    if layers:
        figure = Figure(figsize=(10, 6.8), layout="constrained")
        axes = figure.subplots(2, 2)
        for ax, rows, key, title in ((axes[0, 0], layers, "spectral_radius_estimate", "Sampled layer spectral radius"),
                                     (axes[0, 1], layers, "largest_singular_value_estimate", "Sampled layer singular values"),
                                     (axes[1, 0], layers, "relative_ritz_residual", "Relative Ritz residual"),
                                     (axes[1, 1], sensitivity, "directional_logit_norms", "Output sensitivity along the first PC")):
            values = defaultdict(list)
            for row in rows:
                value = row[key][0] if key == "directional_logit_norms" else row[key]
                if value is not None:
                    values[row["depth"], row["layer"]].append(value)
            for depth in sorted({depth for depth, _ in values}):
                points = sorted((layer, np.mean(values[depth, layer])) for current, layer in values if current == depth)
                ax.plot(*zip(*points), "o-", color=depth_color(depth), label=f"Depth {depth}")
            ax.set(title=title, xlabel="Physical layer")
            if values:
                ax.legend(frameon=False)
        save_figure(figure, path.with_name("jacobian_layers.png"), dpi=140)


@figure_style()
def save_study_figures(destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    model = report["model_variant"]
    representation = report["representations"]
    depths, layers = representation["depths"], representation["layers"]
    for name, cohort in representation["cohorts"].items():
        block = cohort["block_end"]
        if block is None:
            continue
        figure = Figure(figsize=(12.7, 10.3), layout="constrained")
        (decay, rank), (geometry, layer_ax) = figure.subplots(2, 2, height_ratios=(3.2, 6.7))
        for depth, spectrum in zip(depths, block["eigenvalues"], strict=True):
            positive = np.asarray(spectrum[:32])
            positive = positive[positive > 0]
            decay.semilogy(np.arange(1, len(positive) + 1), positive, color=depth_color(depth), label=str(depth))
        decay.set(title="A  Across-prompt covariance spectrum", xlabel="Component", ylabel="Covariance eigenvalue")
        decay.legend(title="Depth", ncols=4, frameon=False)
        rank.plot(depths, block["effective_rank"], "o-")
        rank.set(title="B  Effective rank at each pass end", xlabel="Recurrent depth", ylabel="Effective rank", xticks=depths)
        geometry.plot(depths[1:], cohort["block_geometry"]["mean_adjacent_state_cosine"], "o-")
        geometry.set(title="C  Similarity of adjacent pass states", xlabel="Recurrent depth", ylabel="Mean state cosine", xticks=depths[1:])
        full = cohort.get("full_layers")
        sample = full or cohort["sampled_layers"]
        highest = cohort["highest_depth_layers"]
        if sample is not None:
            sample_label = "all prompts" if full else "sampled prompts"
            layer_grid(figure, layer_ax, sample["effective_rank"], layers, depths,
                       f"D  Layer covariance rank, {sample_label} (n={sample['n']})", "Effective rank")
        elif highest is not None:
            layer_ax.plot(layers, highest["effective_rank"], "o-", markersize=3)
            layer_ax.set(title=f"D  Layer covariance rank at depth {depths[-1]}", xlabel="Physical layer", ylabel="Effective rank")
        figure.suptitle(f"{model} · {name} · pass-end n = {block['n']}")
        save_figure(figure, destination / f"v3_{name.replace('/', '_')}_covariance.png", dpi=140)
        if full:
            figure = Figure(figsize=(12.7, 13.6), layout="constrained")
            axes = figure.subplots(2, 2).flat
            for ax, values, axis_depths, title, label, scale in zip(axes, (
                np.asarray([row["mean_state_norm"] for row in full["across_pass_geometry_by_layer"]]).T,
                np.asarray([row["mean_update_norm"] for row in full["across_pass_geometry_by_layer"]]).T,
                [row["linear_cka"] for row in full["across_pass_subspace"]],
                [row["subspace_overlap"] for row in full["across_pass_subspace"]],
            ), (depths, depths[1:], depths[1:], depths[1:]),
                ("State magnitude", "Update magnitude", "Adjacent-depth linear CKA", "Adjacent-depth top-three subspace overlap"),
                ("L2 norm", "L2 norm", "Similarity", "Squared overlap"), (None, None, (0, 1), (0, 1)), strict=True):
                layer_grid(figure, ax, values, layers, axis_depths, title, label, scale)
            figure.suptitle(f"{model} · {name} · layer and recurrent geometry")
            save_figure(figure, destination / f"v3_{name.replace('/', '_')}_geometry.png", dpi=140)

    pca = representation.get("pca")
    if pca and pca["trajectories"]:
        figure = Figure(figsize=(7.5, 5), layout="constrained")
        ax = figure.subplots()
        groups = defaultdict(list)
        for row in pca["trajectories"]:
            groups[row["cohort"]].append(row["coordinates"])
        for index, (name, traces) in enumerate(sorted(groups.items())):
            color = f"C{index}"
            for trace in traces:
                ax.plot(*np.asarray(trace)[:, :2].T, color=color, alpha=.07)
            center = np.mean(traces, axis=0)[:, :2]
            ax.plot(*center.T, "o-", color=color, label=name)
            for depth, coordinate in zip(depths, center, strict=True):
                ax.annotate(str(depth), coordinate, xytext=(3, 4), textcoords="offset points", color=color)
        ax.set(xlabel="First principal component", ylabel="Second principal component",
               title=f"{model} · held-out trajectories in a shared PCA basis")
        ax.grid(axis="x")
        ax.legend(frameon=False)
        save_figure(figure, destination / "v3_pca_trajectories.png", dpi=140)
        if len(pca["components"]) >= 3:
            figure = Figure(figsize=(8, 6), layout="constrained")
            ax = figure.add_subplot(projection="3d")
            ax.grid(True)
            ax.view_init(elev=24, azim=-52)
            for name, traces in sorted(groups.items()):
                center = np.mean(traces, axis=0)[:, :3]
                ax.plot(*center.T, "o-", label=name)
                for depth, point in zip(depths, center, strict=True):
                    ax.text(*point, str(depth), fontsize=10)
            ax.set(xlabel="PC 1", ylabel="PC 2", zlabel="PC 3", title=f"{model} · mean held-out PCA trajectories")
            ax.legend(frameon=False)
            save_figure(figure, destination / "v3_pca_3d.png", dpi=140)

    alignment = representation.get("refusal_alignment", {}).get("leading_covariance_alignment")
    if alignment is not None:
        figure = Figure(figsize=(7.5, 4), layout="constrained")
        ax = figure.subplots()
        ax.plot(depths, alignment, "o-")
        ax.set(xlabel="Recurrent depth", ylabel="Squared projection onto first three PCs",
               title=f"{model} · refusal direction alignment on held-out unsafe prompts", xticks=depths)
        save_figure(figure, destination / "v3_refusal_alignment.png", dpi=140)
    alignment_grid = representation.get("refusal_alignment", {}).get("layers")
    if alignment_grid:
        figure = Figure(figsize=(12.7, 7), layout="constrained")
        first, second = figure.subplots(1, 2)
        layer_grid(figure, first, alignment_grid["state_covariance_projection"], layers, depths,
                   "Alignment with state covariance", "Squared projection", (0, 1))
        layer_grid(figure, second, alignment_grid["update_covariance_projection"], layers, depths[1:],
                   "Alignment with update covariance", "Squared projection", (0, 1))
        figure.suptitle(f"{model} · fit-only refusal direction and held-out unsafe prompts")
        save_figure(figure, destination / "v3_refusal_alignment_layers.png", dpi=140)

    for name, cohort in report.get("update_spectra", {}).get("cohorts", {}).items():
        if "/fit" in name or "/validation" in name:
            continue
        within = cohort.get("within_pass", {}).get(str(report["window"]))
        across = cohort.get("across_pass", {}).get(str(report["window"]))
        if within is None or across is None:
            continue
        figure = Figure(figsize=(12.7, 13.6), layout="constrained")
        for pair, key, label in zip(figure.subplots(2, 2), ("mean_normalized_entropy", "mean_effective_rank"),
                                    ("Spectral entropy (nats)", "Effective rank"), strict=True):
            layer_grid(figure, pair[0], within[key], layers[within["first_endpoint"]-1:], depths,
                       f"Within-pass {label.lower()}", label)
            layer_grid(figure, pair[1], np.asarray(across[key]).T, layers, depths[across["first_endpoint"]-1:],
                       f"Across-pass {label.lower()}", label)
        figure.suptitle(f"{model} · {name} · row-normalized original prompt updates")
        save_figure(figure, destination / f"v3_{name.replace('/', '_')}_prompt_update_spectra.png", dpi=140)

    if report.get("safety_audit"):
        for label, statistics in report["safety_audit"].items():
            figure = Figure(figsize=(9.5, 3.9), layout="constrained")
            margins, mass = figure.subplots(1, 2, sharex=True)
            for order, values in statistics["orders"].items():
                margins.plot(depths, values["mean_margin"], "o-", label=order)
                mass.plot(depths, values["mean_label_mass"], "o-", label=order)
            margins.axhline(0, color="gray", linewidth=.8)
            margins.set(ylabel="Mean refusal margin", xlabel="Recurrent depth", xticks=depths)
            margins.legend(frameon=False)
            mass.set(ylabel="Mean combined label probability", xlabel="Recurrent depth", ylim=(-.02, 1.02))
            figure.suptitle(f"{model} · XSTest {label} · label order diagnostics")
            save_figure(figure, destination / f"v3_xstest_{label}_label_orders.png", dpi=140)

    comparison = report["transition_comparison"]
    if comparison["layers"]:
        figure = Figure(figsize=(10, 4), layout="constrained")
        axes = figure.subplots(1, 2, sharex=True)
        for ax, metric, label in zip(axes, ("auroc", "average_precision"), ("AUROC", "average precision"), strict=True):
            series = defaultdict(list)
            for layer in comparison["layers"]:
                for name, cohort in layer["cohorts"].items():
                    if metric in cohort["spectral"]:
                        delta = cohort["spectral"][metric] - cohort["baseline"][metric]
                        series[name].append((layer["layer"], delta))
            for name, points in sorted(series.items()):
                ax.plot(*zip(*points), "o-", markersize=3, label=name)
            ax.axhline(0, color="gray", linewidth=.8)
            ax.set(xlabel="Physical layer", ylabel=f"Change in held-out {label}", xticks=(1, 6, 12, 18, layers[-1]))
            if series:
                ax.legend(frameon=False)
        figure.suptitle(f"{model} · added value of spectral entropy · {comparison['endpoint'].replace('_', ' ')}")
        save_figure(figure, destination / "v3_layer_prediction.png", dpi=140)
