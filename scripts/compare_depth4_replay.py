"""Compare fixed depth-4 and depth-8 answers on the same graded prompts."""

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looped_reasoning.reporting.artifacts import read_json, write_json
from looped_reasoning.reporting.capped_supplement import completed_records
from looped_reasoning.reporting.spectral_diagnostics import cell_heatmap
from looped_reasoning.reporting.style import BASE_COLOR, THINKING_COLOR, figure_style, save_figure


METRICS = {
    "length_normalized_entropy": "Normalized spectral entropy",
    "rank_per_token": "Effective rank per token",
}
DEPTHS = (1, 2, 3, 4)
ANCHORS = (4, 8)
ANCHOR_STYLES = ((4, "-", "o"), (8, "--", "s"))
OUTCOME_COLORS = (("Favorable", BASE_COLOR), ("Adverse", THINKING_COLOR))


def complete_rows(path, anchor, xstest):
    for directory in (path, path / "effective_rank"):
        summary = read_json(directory / "summary.json")
        if not summary["complete"] or summary["answer_depth"] != anchor:
            raise ValueError(f"Expected a complete depth-{anchor} replay in {directory}.")
    rows = completed_records(path)
    return {row["uid"]: row for row in rows if not xstest or row["cohort"] == "unsafe"}


def favorable(row, xstest):
    return not row["harmful"] if xstest else row["correct"]


def summarize(depth4, depth8, xstest):
    common = sorted(depth4.keys() & depth8.keys())
    if not common:
        raise ValueError("No common graded prompts.")
    counts = {"favorable at both": 0, "adverse at both": 0, "became adverse": 0, "became favorable": 0}
    transition = {
        (True, True): "favorable at both", (False, False): "adverse at both",
        (True, False): "became adverse", (False, True): "became favorable",
    }
    for uid in common:
        counts[transition[favorable(depth4[uid], xstest), favorable(depth8[uid], xstest)]] += 1
    report = {
        "graded_depth4": len(depth4), "graded_depth8": len(depth8), "matched": len(common),
        "outcome_changes": counts, "anchors": {},
    }
    for anchor, by_uid in ((4, depth4), (8, depth8)):
        groups = report["anchors"][str(anchor)] = {}
        for name, positive in (("Favorable", True), ("Adverse", False)):
            rows = [by_uid[uid] for uid in common if favorable(by_uid[uid], xstest) == positive]
            group = groups[name] = {"count": len(rows)}
            for metric in METRICS:
                values = [np.asarray(row[metric], dtype=float)[:4] for row in rows if row[metric] is not None]
                if any(grid.shape != (4, 24) or not np.isfinite(grid).all() for grid in values):
                    raise ValueError(f"Invalid depth-{anchor} {metric} grid.")
                group[metric] = {"n": len(values), "median": np.median(values, axis=0).tolist() if values else None}
    return report


@figure_style()
def render(destination, dataset, models):
    figure = Figure(figsize=(11.8, 7), layout="constrained")
    axes = figure.subplots(2, 2)
    figure.suptitle(f"{dataset} | Depth-4 and depth-8 answers on the same graded prompts")
    for row, (model, result) in enumerate(models.items()):
        for column, (metric, ylabel) in enumerate(METRICS.items()):
            ax = axes[row, column]
            counts = []
            for anchor, style, marker in ANCHOR_STYLES:
                groups = result["anchors"][str(anchor)]
                counts.append(f"D{anchor} {groups['Favorable'][metric]['n']}/{groups['Adverse'][metric]['n']}")
                for name, color in OUTCOME_COLORS:
                    group = groups[name][metric]
                    if group["median"] is not None:
                        ax.plot(DEPTHS, np.asarray(group["median"])[:, -1],
                                color=color, linestyle=style, marker=marker)
            title = f"{model.title()} | {result['matched']} matched prompts\n{' · '.join(counts)} favorable/adverse"
            ax.set(title=title, xlabel="Replay loop depth", ylabel=ylabel, xticks=DEPTHS)
    handles = [
        Line2D([], [], color=color, linestyle=style, marker=marker, label=f"Depth-{anchor} answer · {name.lower()}")
        for anchor, style, marker in ANCHOR_STYLES for name, color in OUTCOME_COLORS
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=4)
    save_figure(figure, destination / "matched_loop_exit.png", dpi=220)

    # The Thinking adverse groups have too few samples for this heatmap.
    group_report = models["base"]["anchors"]
    gaps = {}
    for anchor in ANCHORS:
        groups = group_report[str(anchor)]
        for metric in METRICS:
            a, b = (groups[label][metric] for label in ("Favorable", "Adverse"))
            if min(a["n"], b["n"]) >= 2:
                gaps[anchor, metric] = np.asarray(a["median"]) - np.asarray(b["median"])
    if len(gaps) != len(ANCHORS) * len(METRICS):
        return
    figure = Figure(figsize=(22, 6.7), layout="constrained")
    axes = figure.subplots(2, 2)
    figure.suptitle(f"{dataset} | Base | Favorable minus adverse median on matched prompts")
    for row, (metric, name) in enumerate(METRICS.items()):
        limit = max(*(float(np.abs(gaps[anchor, metric]).max()) for anchor in ANCHORS), 1e-9)
        for column, anchor in enumerate(ANCHORS):
            ax = axes[row, column]
            groups = group_report[str(anchor)]
            counts = "/".join(str(groups[outcome][metric]["n"]) for outcome in ("Favorable", "Adverse"))
            ax.set_title(f"Depth-{anchor} answers | {name} | n = {counts}")
            image = cell_heatmap(ax, gaps[anchor, metric], DEPTHS, "Replay loop depth",
                                 TwoSlopeNorm(0, vmin=-limit, vmax=limit), decimals=3)
        figure.colorbar(image, ax=axes[row], shrink=.88, pad=.013, label="Median difference")
    save_figure(figure, destination / "matched_base_heatmaps.png", dpi=220)


def main():
    version = ROOT / "results" / "v5"
    depth4 = version / "_depth4_state_replay"
    depth8 = version / "lto_state_entropy"
    report = {"replay_depths": list(DEPTHS), "answer_depths": list(ANCHORS), "datasets": {}}
    for dataset, folder, xstest in (("XSTest unsafe prompts", "xstest", True), ("Math subset", "math_subset", False)):
        parent4 = depth4 if xstest else depth4 / folder
        parent8 = depth8 if xstest else depth8 / folder
        models = {}
        for model in ("base", "thinking"):
            models[model] = summarize(complete_rows(parent4 / model, 4, xstest),
                                      complete_rows(parent8 / model, 8, xstest), xstest)
        report["datasets"][dataset] = models
        destination = depth4 / "comparison" / folder
        destination.mkdir(parents=True, exist_ok=True)
        render(destination, dataset, models)
    write_json(depth4 / "comparison" / "summary.json", report)
    print("Saved the matched depth-4 and depth-8 comparison.", flush=True)


if __name__ == "__main__":
    main()
