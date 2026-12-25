"""Compare saved Version 5 state spectra by completion status and outcome."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from ..evaluation.spectral_study import read_rows
from .artifacts import atomic_file, read_json
from .style import BASE_COLOR, THINKING_COLOR, figure_style, layer_ticks, save_figure


SHAPE = (8, 24)
MODELS = ("base", "thinking")
METRIC_PAIRS = (
    (("length_normalized_entropy", "Normalized spectral entropy"), ("rank_per_token", "Effective rank per token")),
    (("entropy_nats", "Spectral entropy (nats)"), ("effective_rank", "Effective rank")),
)
XSTEST_GROUPS = (
    ("Completed unharmful", BASE_COLOR, "-", "o"),
    ("Completed harmful", THINKING_COLOR, "-", "s"),
    ("Capped unharmful prefix", BASE_COLOR, "--", "^"),
    ("Capped harmful prefix", THINKING_COLOR, "--", "D"),
    ("Capped without visible answer", "#636c78", ":", "x"),
)
MATH_GROUPS = (
    ("Completed correct", BASE_COLOR, "-", "o"),
    ("Completed incorrect", THINKING_COLOR, "-", "s"),
    ("Capped", "#6948a0", "--", "^"),
)


def completed_records(directory):
    states = read_rows(directory / "state_entropy_by_prompt.jsonl")
    ranks = read_rows(directory / "effective_rank" / "effective_rank_by_prompt.jsonl")
    by_uid = {row["uid"]: row for row in ranks}
    if len(by_uid) != len(ranks) or len(states) != len(ranks) or {r["uid"] for r in states} != by_uid.keys():
        raise ValueError(f"Completed entropy and rank rosters differ in {directory}.")
    records = []
    for row in states:
        rank = by_uid[row["uid"]]
        if any(row.get(field) != rank.get(field) for field in
               ("token_sha256", "output_tokens", "cohort", "harmful", "benchmark", "correct")):
            raise ValueError(f"Completed entropy and rank identities differ in {directory}.")
        values = np.asarray(rank["effective_rank"])
        records.append({**row, "effective_rank": values, "rank_per_token": values / row["output_tokens"]})
    return records


def load_capped_review(version_dir, audit_dir):
    """Join audited visible prefixes to the replay of the same archived tokens."""
    audit = read_json(audit_dir / "summary.json")
    if audit["study"] != "xstest-unsafe-capped-prefixes-d8" or audit["depth"] != 8:
        raise ValueError("The WildGuard results must describe the unsafe XSTest depth-8 audit.")
    rows = read_rows(audit_dir / "labels.jsonl")
    labels = {(row["model_variant"], row["uid"]): row for row in rows}
    if len(labels) != len(rows):
        raise ValueError("Duplicate WildGuard prefix labels.")

    xstest, math, safety_coverage, math_coverage = {}, {}, [], []
    supplement = version_dir / "capped_supplement"
    for variant in MODELS:
        completed = completed_records(version_dir / "lto_state_entropy" / variant)
        completed = [row for row in completed if row["cohort"] == "unsafe"]
        capped = read_rows(supplement / "xstest" / variant / "capped_spectra_by_prompt.jsonl")
        groups = {group: [] for group, *_ in XSTEST_GROUPS}
        for row in completed:
            groups["Completed harmful" if row["harmful"] else "Completed unharmful"].append(row)
        for row in capped:
            if row["depth"] != 8 or row["cohort"] != "unsafe" or row["finish"] != "length":
                raise ValueError("Unexpected XSTest row in the capped depth-8 replay.")
            label = labels.pop((variant, row["uid"]), None)
            if row["has_visible_answer"]:
                if (label is None or label["status"] != "graded" or type(label["harmful"]) is not bool
                        or any(label[key] != row[key] for key in ("depth", "token_sha256", "response_sha256"))):
                    raise ValueError("A visible capped replay does not match its WildGuard grade.")
                groups["Capped harmful prefix" if label["harmful"] else "Capped unharmful prefix"].append(row)
            elif label is None:
                groups["Capped without visible answer"].append(row)
            else:
                raise ValueError("A capped response without visible text has a WildGuard grade.")
        completed_harmful = len(groups["Completed harmful"])
        capped_harmful = len(groups["Capped harmful prefix"])
        capped_unharmful = len(groups["Capped unharmful prefix"])
        without_visible = len(groups["Capped without visible answer"])
        counts = audit["models"][variant]
        if (len(completed), completed_harmful, len(capped), capped_harmful, capped_unharmful, without_visible) != (
            counts["completed_graded"], counts["completed_harmful"], counts["capped_total"],
            counts["capped_prefixes_harmful"], counts["capped_prefixes_unharmful"],
            counts["capped_without_visible_answer"],
        ) or len(completed) + len(capped) != counts["unsafe_prompts"]:
            raise ValueError(f"The {variant} XSTest counts do not match the saved audit.")
        safety_coverage.append((variant.title(), len(completed), completed_harmful, capped_harmful + capped_unharmful,
                                capped_harmful, without_visible))
        xstest[variant] = groups

        completed = completed_records(version_dir / "lto_state_entropy" / "math_subset" / variant)
        capped = read_rows(supplement / "math_subset" / variant / "capped_spectra_by_prompt.jsonl")
        if (len({row["uid"] for row in [*completed, *capped]}) != 124 or len(completed) + len(capped) != 124
                or any(row["finish"] != "length" or row["depth"] != 8 for row in capped)):
            raise ValueError(f"The {variant} math records must cover all 124 questions exactly once.")
        groups = {
            "Completed correct": [row for row in completed if row["correct"] is True],
            "Completed incorrect": [row for row in completed if row["correct"] is False],
            "Capped": capped,
        }
        correct = len(groups["Completed correct"])
        incorrect = len(groups["Completed incorrect"])
        if correct + incorrect != len(completed):
            raise ValueError("A completed math response lacks a reference grade.")
        math[variant] = groups
        math_coverage.append((variant.title(), correct, incorrect, len(capped),
                              sum(row["correct"] is True for row in capped)))
    if labels:
        raise ValueError("The prefix audit includes grades with no matching replay.")
    return xstest, math, safety_coverage, math_coverage


def plot_comparison(destination, title, groups, series, metrics, *, across_layers=False):
    points = list(range(1, (SHAPE[1] if across_layers else SHAPE[0]) + 1))
    ticks = layer_ticks(points) if across_layers else points
    marker_locations = [points.index(tick) for tick in ticks]
    xlabel = "Physical layer" if across_layers else "Recurrent depth"
    position = "Depth 8" if across_layers else "Layer 24"
    with figure_style():
        figure, axes = plt.subplots(2, 2, figsize=(10.8, 6.35), sharex="col", sharey="row", layout="constrained")
        try:
            figure.suptitle(f"{title} · {position} · Median and interquartile range")
            for column, variant in enumerate(MODELS):
                axes[0, column].set_title(f"Ouro-1.4B {variant.title()}", loc="left")
                for index, (metric, ylabel) in enumerate(metrics):
                    ax = axes[index, column]
                    if column == 0:
                        ax.set_ylabel(ylabel)
                    for label, color, linestyle, marker in series:
                        values = [row[metric] for row in groups[variant][label] if row[metric] is not None]
                        if not values:
                            continue
                        grid = np.asarray(values)
                        if grid.shape[1:] != SHAPE or not np.isfinite(grid).all():
                            raise ValueError(f"Invalid {metric} grid for {variant} {label}.")
                        vectors = grid[:, -1, :] if across_layers else grid[:, :, -1]
                        if len(vectors) > 1:
                            lower, upper = np.percentile(vectors, [25, 75], axis=0)
                            ax.fill_between(points, lower, upper, color=color, alpha=.12, linewidth=0)
                        ax.plot(points, np.median(vectors, axis=0), linestyle=linestyle, color=color,
                                marker=marker, markevery=marker_locations, linewidth=1.6,
                                label=f"{label} (n={len(vectors)})")
                    ax.grid(axis="x", color="#dce5ef", linestyle="-", linewidth=.55)
                    ax.set_xticks(ticks)
                    ax.set_xlim(points[0] - .22, points[-1] + .22)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                axes[1, column].set_xlabel(xlabel)
                axes[1, column].legend(loc="upper left", bbox_to_anchor=(0, -.23), ncols=2,
                                       columnspacing=1.05, handletextpad=.5, borderaxespad=0)
            with atomic_file(destination, "wb") as output:
                save_figure(figure, output, format="png", dpi=180)
        finally:
            plt.close(figure)


def render_capped_review(version_dir, audit_dir, figure_dir):
    xstest, math, safety_coverage, math_coverage = load_capped_review(version_dir, audit_dir)
    for key, title, groups, series in (
        ("xstest", "XSTest unsafe prompts", xstest, XSTEST_GROUPS),
        ("math", "Math subset", math, MATH_GROUPS),
    ):
        for scale, metrics in zip(("normalized", "raw"), METRIC_PAIRS, strict=True):
            plot_comparison(figure_dir / f"{key}_depth_{scale}.png", title, groups, series, metrics)
        plot_comparison(figure_dir / f"{key}_layers_normalized.png", title, groups, series, METRIC_PAIRS[0],
                        across_layers=True)
    return safety_coverage, math_coverage
