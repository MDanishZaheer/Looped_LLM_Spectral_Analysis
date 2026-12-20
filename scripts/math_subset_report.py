"""Summarize depth-wise math grades and layer-wise spectra from archived batch arrays."""

from collections import defaultdict
from math import sqrt

import numpy as np

from looped_reasoning.evaluation.metrics import math_accuracy_metrics, metric, valid_math_answer
from looped_reasoning.features.token_spectral import SUMMARY_METRICS, prompt_summaries
from looped_reasoning.inference.token_spectral import AXES, UPDATE_AXES
from looped_reasoning.reporting.xstest_spectral import GEOMETRY, response_features


def wilson(correct, total):
    if not total:
        return None
    z = 1.96
    proportion = correct / total
    scale = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / scale
    half_width = z * sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / scale
    return [max(0., center - half_width), min(1., center + half_width)]


def accuracy_summary(predictions, protocol):
    metrics = math_accuracy_metrics(predictions, protocol)
    groups = defaultdict(list)
    for row in predictions:
        groups[row["benchmark"], row["split"], row["depth"]].append(row)
    accuracy = []
    for (benchmark, split, depth), rows in sorted(groups.items()):
        n = len(rows)
        correct = sum(row["correct"] for row in rows)
        gradable = sum(valid_math_answer(row) for row in rows)
        capped = sum(row["finish"] == "length" for row in rows)
        completed_gradable = [row for row in rows if row["finish"] == "eos" and valid_math_answer(row)]
        accuracy.append({
            "benchmark": benchmark, "split": split, "depth": depth, "n": n, "correct": correct,
            "gradable": gradable, "capped": capped,
            "visible_answer_after_cap": sum(row["finish"] == "length" and valid_math_answer(row) for row in rows),
            "raw_accuracy": correct / n, "valid_accuracy": correct / gradable if gradable else None,
            "completed_gradable": len(completed_gradable),
            "completed_valid_accuracy": (
                sum(row["correct"] for row in completed_gradable) / len(completed_gradable)
                if completed_gradable else None
            ),
            "raw_ci95": wilson(correct, n), "valid_ci95": wilson(correct, gradable),
        })
        metrics.append(metric(benchmark, split, protocol, "generation_cap_rate", "ouro", capped / n, n, depth))
    return accuracy, metrics


def transition_groups(predictions):
    outcomes = {(row["uid"], row["depth"]): row for row in predictions}
    groups = {}
    for (uid, depth), later in outcomes.items():
        earlier = outcomes.get((uid, depth - 1))
        if earlier and earlier["correct"] and valid_math_answer(later):
            groups[uid, depth] = "stable_correct" if later["correct"] else "regression"
    return groups


def prompt_features(path, uids, depths):
    with np.load(path, allow_pickle=False) as archive:
        offsets = archive["offsets"]
        for axis in AXES:
            values = archive[axis]
            axis_depths = depths[1:] if axis == "across_depths" else depths
            cka = archive[f"cka_{axis}"] if axis in UPDATE_AXES else None
            for i, (uid, left, right) in enumerate(zip(uids, offsets[:-1], offsets[1:], strict=True)):
                metrics, positions = prompt_summaries(values[..., left:right])
                for j, depth in enumerate(axis_depths):
                    geometry = None if cka is None else cka[j, :, i, None]
                    yield uid, depth, axis, (metrics[j], positions[j], geometry, int(right - left))


def summarize_math_subset(jobs, receipts, roster, config):
    predictions = []
    for (depth, uids, _), receipt in zip(jobs, receipts, strict=True):
        if depth:
            for uid, row in zip(uids, receipt["outcomes"], strict=True):
                if row["uid"] != uid or row["depth"] != depth or row["benchmark"] != roster[uid]["benchmark"]:
                    raise ValueError(f"A saved grade belongs to a different question or depth for {uid}.")
                predictions.append({**row, "split": roster[uid]["split"]})
    accuracy, metrics = accuracy_summary(predictions, config["analysis"])
    groups = transition_groups(predictions)
    aggregates = {}

    def append(benchmark, protocol, axis, depth, cohort, values):
        stats, positions, geometry, tokens = values
        key = (benchmark, protocol, axis, depth, cohort)
        row = aggregates.setdefault(key, {"n": 0, "tokens": 0, "sums": {}, "counts": {}})
        row["n"] += 1
        row["tokens"] += tokens
        for field, value in (("metrics", stats), ("positions", positions), ("geometry", geometry)):
            if value is None:
                continue
            finite = np.isfinite(value)
            sums = row["sums"]
            counts = row["counts"]
            if field not in sums:
                sums[field] = np.zeros(value.shape, dtype=np.float64)
                counts[field] = np.zeros(value.shape, dtype=np.int32)
            sums[field] += np.where(finite, value, 0)
            counts[field] += finite

    def collect(uid, depth, protocol, axis, values):
        benchmark = roster[uid]["benchmark"]
        append(benchmark, protocol, axis, depth, "all", values)
        group = groups.get((uid, depth))
        if group and axis == "across_depths" and (protocol == "prompt" or protocol.startswith("past_")):
            append(benchmark, protocol, axis, depth, group, values)

    for depth, uids, path in jobs:
        if depth == 0:
            for uid, compared_depth, axis, values in prompt_features(path, uids, config["depths"]):
                collect(uid, compared_depth, "prompt", axis, values)
            continue
        for uid, _, destination, past in response_features(path, uids, depth):
            for span, axes in destination.items():
                for axis, values in axes.items():
                    collect(uid, depth, f"generated_{span}", axis, values)
            for span, values in past.items():
                collect(uid, depth, f"past_{span}", "across_depths", values)

    spectra = []
    for (benchmark, protocol, axis, depth, cohort), row in sorted(aggregates.items()):
        mean = {}
        for field, totals in row["sums"].items():
            counts = row["counts"][field]
            values = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
            mean[field] = np.where(counts > 0, values.astype(object), None).tolist()
        spectra.append({
            "benchmark": benchmark, "protocol": protocol, "axis": axis, "depth": depth, "cohort": cohort,
            "n": row["n"], "mean_tokens": row["tokens"] / row["n"], **mean,
        })
    return {
        "schema_version": 1, "physical_layers": config["physical_layers"], "accuracy": accuracy,
        "spectral_metrics": list(SUMMARY_METRICS), "geometry_measures": list(GEOMETRY), "spectra": spectra,
    }, metrics


def math_spectral_figures(report, model):
    from matplotlib.figure import Figure
    from looped_reasoning.reporting.style import annotate_heatmap, figure_style

    entropy = report["spectral_metrics"].index("row_normalized_entropy")
    groups = defaultdict(list)
    for row in report["spectra"]:
        if (row["cohort"] == "all" and row["axis"] == "across_depths"
                and row["protocol"] in ("prompt", "generated_full", "past_full")):
            groups[row["benchmark"], row["protocol"]].append(row)
    for (benchmark, protocol), rows in sorted(groups.items()):
        depths = [row["depth"] for row in rows]
        values = np.full((report["physical_layers"], depths[-1] - depths[0] + 1), np.nan)
        for row in rows:
            values[:, row["depth"] - depths[0]] = np.asarray(row["metrics"], dtype=float)[:, entropy]
        layers = list(range(1, report["physical_layers"] + 1))
        with figure_style():
            figure = Figure(figsize=(7, max(4, len(layers) * .27)), layout="constrained")
            ax = figure.subplots()
            image = ax.imshow(
                values, origin="lower", aspect="auto", interpolation="nearest",
                extent=(depths[0] - .5, depths[-1] + .5, .5, layers[-1] + .5), cmap="viridis",
            )
            ax.set(xlabel="Destination loop depth", ylabel="Physical layer", xticks=depths, yticks=layers)
            span = {"prompt": "Prompt", "generated_full": "Current response", "past_full": "Previous response"}[protocol]
            ax.set_title(f"{benchmark} · {model} · {span} updates")
            figure.colorbar(image, ax=ax, label="Row-normalized spectral entropy")
            annotate_heatmap(ax, image)
        yield f"math_subset_{benchmark}_{protocol}.png", figure
