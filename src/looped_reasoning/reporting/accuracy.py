"""Accuracy curves and adjacent-depth changes for each evaluation dataset."""

import json
from collections import defaultdict

from matplotlib.figure import Figure

from ..evaluation.metrics import MATH_ACCURACY, SAFETY_ACCURACY, math_accuracy_metrics, safety_accuracy_metrics
from .artifacts import read_json
from .results import Metric
from .style import figure_style, save_figure


ACCURACY_NAMES = frozenset((*MATH_ACCURACY, *SAFETY_ACCURACY))


def archived_accuracy_metrics(run, saved):
    """Supply accuracy rows for earlier results using the saved decisions or grades."""
    if any(row.name in (MATH_ACCURACY[-1], SAFETY_ACCURACY[0]) for row in saved):
        return []
    config_path = run / "config.json"
    if not config_path.is_file():
        return []
    config = read_json(config_path)
    safety = config.get("task") == "safety"
    artifact = run / "artifacts" / ("safety_decisions.jsonl" if safety else "predictions.jsonl")
    if not artifact.is_file():
        return []
    calculate = safety_accuracy_metrics if safety else math_accuracy_metrics
    with artifact.open(encoding="utf-8") as stream:
        computed = calculate((json.loads(line) for line in stream), config["protocol"])
    existing = {(row.benchmark, row.split, row.name, row.depth) for row in saved}
    return [
        Metric(run_id=run.name, **row) for row in computed
        if (row["benchmark"], row["split"], row["name"], row["depth"]) not in existing
    ]


def accuracy_figures(metrics):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in metrics:
        if row["name"] in ACCURACY_NAMES:
            groups[row["benchmark"], row["split"]][row["name"]][row["depth"]] = row["value"]

    for (benchmark, split), series in sorted(groups.items()):
        raw, valid, change = SAFETY_ACCURACY if SAFETY_ACCURACY[0] in series else MATH_ACCURACY
        depths = sorted(series[raw])
        figure = Figure(figsize=(9.5, 4.2), layout="constrained")
        left, right = figure.subplots(1, 2, sharex=True)
        left.plot(depths, [100 * series[raw][depth] for depth in depths], "o-", label="Raw (all prompts)")
        if series[valid]:
            valid_label = "Valid only (decisive labels)" if raw == SAFETY_ACCURACY[0] else "Valid only (gradable answers)"
            values = [100 * series[valid].get(depth, float("nan")) for depth in depths]
            left.plot(depths, values, "s--", label=valid_label)
        left.set(ylabel="Accuracy (%)", ylim=(-2, 102))
        left.legend()
        changes = sorted(series[change].items())
        if changes:
            step_depths, differences = zip(*changes)
            colors = ["#a84b3e" if value < 0 else "#287462" for value in differences]
            right.bar(step_depths, differences, color=colors, width=0.62)
        right.axhline(0, color="gray", linewidth=1)
        right.set(ylabel="Accuracy change (percentage points)", title="Change from previous depth")
        left.set(xlabel="Recurrent depth", xticks=depths)
        right.set_xlabel("Recurrent depth")
        title = "decision accuracy" if raw == SAFETY_ACCURACY[0] else "answer accuracy"
        figure.suptitle(f"{benchmark} · {split} · {title}")
        yield f"{benchmark}_{split}_accuracy.png", figure


@figure_style()
def save_accuracy_figures(destination, metrics):
    destination.mkdir(parents=True, exist_ok=True)
    for name, figure in accuracy_figures(metrics):
        save_figure(figure, destination / name, dpi=140)
