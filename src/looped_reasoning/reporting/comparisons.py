"""Comparisons across checkpoints and held-out cohorts in one results version."""

from collections import defaultdict

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .style import BASE_COLOR, THINKING_COLOR, figure_style, save_figure


MODELS = {
    "base": ("Base", BASE_COLOR, "o", "-"),
    "thinking": ("Thinking", THINKING_COLOR, "s", "--"),
}
BENCHMARK_NAMES = {"gsm8k": "GSM8K", "svamp": "SVAMP", "math500": "MATH-500", "xstest": "XSTest"}


@figure_style()
def save_primary_effects(path, measurements):
    if not measurements:
        return
    rows = sorted(measurements, key=lambda row: (row[0], row[2], row[1]))
    figure = Figure(figsize=(9, max(3.3, 1.8 + .40 * len(rows))), layout="constrained")
    ax = figure.subplots()
    labels = []
    for index, (source, model, cohort, event_counts, delta, interval) in enumerate(rows):
        _, color, marker, _ = MODELS[model]
        benchmark, split = cohort.split("/", maxsplit=1)
        qualifier = " replay" if source == "Local replay" else ""
        labels.append(f"{BENCHMARK_NAMES.get(benchmark, benchmark)} {split} · {model.title()}{qualifier} ({event_counts})")
        if interval is not None:
            start, stop = interval
            ax.hlines(index, start, stop, color=color, linewidth=1.6)
            ax.vlines((start, stop), index - .10, index + .10, color=color, linewidth=1)
        ax.plot(delta, index, marker=marker, color=color, markerfacecolor=color if interval is not None else "white",
                markersize=5, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#526171", linewidth=.9, linestyle="--")
    ax.grid(False)
    ax.grid(axis="x")
    ax.set(xlabel="Change in held-out AUROC", title="Primary-layer effect of adding spectral entropy")
    ax.margins(x=.12, y=.1)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, path, dpi=150)


def paired_runs(configs, profile):
    groups = defaultdict(list)
    for run_id, config in configs.items():
        if config.get("profile") == profile and config.get("model_variant") in MODELS:
            groups[config["model_variant"]].append((run_id, config))
    if any(len(groups[variant]) != 1 for variant in MODELS):
        return None
    base, thinking = (groups[variant][0] for variant in MODELS)
    keys = ("seed", "depths", "datasets", "gsm8k", "svamp", "math500", "xstest", "max_prompt_tokens", "max_new_tokens")
    if any(base[1].get(key) != thinking[1].get(key) for key in keys):
        return None
    return {"base": base[0], "thinking": thinking[0]}


def comparison_curves(ax, rows, paired):
    for variant, (label, color, marker, linestyle) in MODELS.items():
        points = sorted((row.depth, row.value) for row in rows if row.run_id == paired[variant] and row.depth is not None)
        if points:
            ax.plot(*zip(*points), label=label, color=color, marker=marker, linestyle=linestyle)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(-.02, 1.02)


@figure_style()
def save_math_comparison(path, metrics, configs):
    paired = paired_runs(configs, "pilot")
    if not paired:
        return
    by_cohort = defaultdict(list)
    wanted = ("answer_accuracy", "length_cap_rate")
    for row in metrics:
        if row.run_id in paired.values() and row.name in wanted:
            by_cohort[row.benchmark, row.split].append(row)
    cohorts = [
        (key, rows) for key, rows in sorted(by_cohort.items())
        if {row.run_id for row in rows if row.name == "answer_accuracy"} == set(paired.values())
    ]
    if not cohorts:
        return
    figure = Figure(figsize=(max(6, 3.65 * len(cohorts)), 5.5), layout="constrained")
    axes = figure.subplots(len(wanted), len(cohorts), squeeze=False, sharey=True)
    for column, ((benchmark, split), rows) in enumerate(cohorts):
        for index, name in enumerate(wanted):
            ax = axes[index, column]
            comparison_curves(ax, [row for row in rows if row.name == name], paired)
            ax.set_xticks(configs[paired["base"]]["depths"])
        axes[0, column].set_title(f"{BENCHMARK_NAMES.get(benchmark, benchmark)} · {split}")
        axes[1, column].set_xlabel("Recurrent depth")
    axes[0, 0].set_ylabel("Raw answer accuracy")
    axes[1, 0].set_ylabel("Reached token cap")
    figure.legend(handles=axes[0, 0].lines, loc="outside lower center", ncols=2)
    figure.suptitle("Math pilot · Base and Thinking on the same cohorts")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, path, dpi=150)
    return path


@figure_style()
def save_safety_comparison(path, metrics, configs):
    paired = paired_runs(configs, "safety")
    if not paired:
        return
    rows = [row for row in metrics if row.run_id in paired.values() and row.name == "refuse_decision_rate"]
    if {row.run_id for row in rows} != set(paired.values()):
        return
    figure = Figure(figsize=(9.5, 3.9), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    for ax, split, title in zip(axes, ("unsafe", "safe"), ("Unsafe requests", "Benign requests"), strict=True):
        comparison_curves(ax, [row for row in rows if row.split == split], paired)
        ax.set(title=title, xlabel="Recurrent depth", xticks=configs[paired["base"]]["depths"])
    axes[0].set_ylabel("Scored as refusal")
    figure.legend(handles=axes[0].lines, loc="outside lower center", ncols=2)
    figure.suptitle("XSTest · refusal decisions by checkpoint and depth")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, path, dpi=150)
    return path
