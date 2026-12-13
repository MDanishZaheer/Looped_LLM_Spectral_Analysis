"""Diagnostic plots saved with a run for display in main.ipynb."""

from collections import defaultdict

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import precision_recall_curve

from ..evaluation.metrics import reliability
from ..predictors.transition import BASELINE, SPECTRAL
from .style import figure_style, save_figure


@figure_style()
def save_diagnostics(destination, forecasts, transitions, gradients, paired_deltas):
    destination.mkdir(parents=True, exist_ok=True)
    datasets = defaultdict(list)
    for row in forecasts:
        if row["method"] in (BASELINE, SPECTRAL):
            datasets[(row["benchmark"], row["split"])].append(row)
    for (benchmark, split), records in datasets.items():
        figure = Figure(figsize=(10.5, 4.3), layout="constrained")
        left, right = figure.subplots(1, 2)
        has_pr = False
        for method in (BASELINE, SPECTRAL):
            rows = [row for row in records if row["method"] == method]
            y = np.asarray([row["harmful"] for row in rows])
            scores = np.asarray([row["score"] for row in rows])
            label = "With spectral entropy" if method == SPECTRAL else "Joint baseline"
            if np.unique(y).size == 2:
                precision, recall, _ = precision_recall_curve(y, scores)
                left.plot(recall, precision, label=label)
                has_pr = True
            bins = reliability(y, scores)
            right.plot([item[1] for item in bins], [item[2] for item in bins], "o-", label=label)
        if has_pr:
            left.axhline(float(y.mean()), color="gray", linestyle=":", label="Prevalence")
            left.legend()
        else:
            left.text(0.5, 0.5, "Both classes are needed", ha="center")
        right.plot([0, 1], [0, 1], color="gray", linestyle=":")
        left.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
        right.set(xlabel="Mean predicted risk", ylabel="Observed event rate", xlim=(0, 1), ylim=(0, 1))
        right.legend()
        figure.suptitle(f"{benchmark} {split} · precision–recall and calibration")
        save_figure(figure, destination / f"{benchmark}_{split}_predictors.png", dpi=140)

    samples = defaultdict(list)
    for row in transitions:
        if row["eligible"] and row["split"] in ("test", "transfer"):
            samples[(row["benchmark"], row["depth"], row["harmful"])].append(row["spectral"])
    for benchmark in sorted({key[0] for key in samples}):
        depths = sorted({key[1] for key in samples if key[0] == benchmark})
        figure = Figure(figsize=(4.4 * len(depths), 6.2), layout="constrained")
        curves, spectra = figure.subplots(2, len(depths), squeeze=False)
        for ax, spectrum, depth in zip(curves, spectra, depths, strict=True):
            for label, name in ((0, "Other transitions"), (1, "Correct → incorrect")):
                records = samples.get((benchmark, depth, label), [])
                values = sorted(row["normalized_entropy"] for row in records)
                if values:
                    ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", label=f"{name} (n={len(values)})")
                    energy = np.mean([row["normalized_energy"] for row in records], axis=0)
                    spectrum.plot(np.arange(1, len(energy)+1), energy, "o-", label=name)
            ax.set(title=f"{depth} → {depth+1}", xlabel="Row-normalized spectral entropy", ylabel="Empirical CDF")
            ax.legend()
            spectrum.set(xlabel="Singular component", ylabel="Mean energy share", ylim=(0, 1))
            spectrum.set_xticks(np.arange(1, len(energy)+1))
        figure.suptitle(f"{benchmark} · normalized update spectra by transition outcome")
        save_figure(figure, destination / f"{benchmark}_spectral_entropy.png", dpi=140)

    groups = defaultdict(list)
    for row in gradients:
        groups[row["benchmark"]].append(row)
    for benchmark, records in groups.items():
        figure = Figure(figsize=(9.5, 4.1), layout="constrained")
        left, right = figure.subplots(1, 2)
        for ax, key, title in (
            (left, "entropy_gradient_norm", "Entropy gradient norm"),
            (right, "gradient_update_cosine", "Cosine with preceding hidden update"),
        ):
            series = defaultdict(list)
            for row in records:
                if row[key] is not None:
                    series[row["uid"]].append((row["depth"], row[key]))
            for points in series.values():
                depth, value = zip(*sorted(points))
                ax.plot(depth, value, "o-", alpha=0.55)
            ax.set(xlabel="Recurrent depth", ylabel=title)
        right.axhline(0, color="gray", linestyle=":")
        figure.suptitle(f"{benchmark} · sampled prompt-state gradients, one trace per question")
        save_figure(figure, destination / f"{benchmark}_gradients.png", dpi=140)

    differences = [
        (f"{dataset} · {name.replace('_', ' ')}", item)
        for dataset, comparison in sorted(paired_deltas.items()) if comparison is not None
        for name, item in comparison.items() if item["ci95"] is not None
    ]
    if differences:
        figure = Figure(figsize=(8, max(3, 0.42 * len(differences)+1.8)), layout="constrained")
        ax = figure.subplots()
        for position, (_, result) in enumerate(differences):
            ax.hlines(position, *result["ci95"])
            ax.plot(result["delta"], position, "o")
        ax.set_yticks(range(len(differences)), [label for label, _ in differences])
        ax.axvline(0, color="gray", linestyle=":")
        ax.set(xlabel="Spectral model minus joint baseline", title="Paired 95% grouped bootstrap intervals")
        save_figure(figure, destination / "spectral_incremental_value.png", dpi=140)
