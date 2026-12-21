"""Grouped early-warning comparisons for WildGuard-labeled harmful answers."""

from importlib.metadata import version

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.metrics import paired_bootstrap


BASELINE = ("depth", "update_magnitude")
WITH_LENGTH = (*BASELINE, "prompt_tokens")
FEATURES = {
    "baseline": BASELINE,
    "entropy": (*BASELINE, "entropy"),
    "baseline_with_length": WITH_LENGTH,
    "entropy_with_length": (*WITH_LENGTH, "entropy"),
    "spectrum_with_length": (*WITH_LENGTH, "entropy", "leading_share", "spectral_gap_share"),
}
COMPARISONS = (
    ("baseline", "entropy"),
    ("baseline_with_length", "entropy_with_length"),
    ("baseline_with_length", "spectrum_with_length"),
)
FOLDS = 5


def metrics(labels, predictions):
    return {
        "auroc": float(roc_auc_score(labels, predictions)),
        "average_precision": float(average_precision_score(labels, predictions)),
    }


def cross_validate(designs, labels, row_groups, group_labels, seed):
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    scores = {name: np.empty(len(labels)) for name in designs}
    fold_counts = []
    for _, test_groups in folds.split(group_labels, group_labels):
        test = np.isin(row_groups, test_groups)
        train = ~test
        for name, design in designs.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, tol=1e-9))
            model.fit(design[train], labels[train])
            scores[name][test] = model.predict_proba(design[test])[:, 1]
        fold_counts.append({
            "prompts": len(test_groups), "transitions": int(test.sum()), "events": int(labels[test].sum()),
        })
    return scores, fold_counts


def compare_predictors(rows, *, seed, bootstrap_repeats, split_repeats):
    """Compare pooled out-of-fold scores and resample paired predictions by prompt."""
    if min(bootstrap_repeats, split_repeats) < 1:
        raise ValueError("Use positive repeat counts.")
    if not rows:
        raise ValueError("No eligible transitions have both an earlier spectral update and a WildGuard outcome.")
    _, row_groups = np.unique([row["group"] for row in rows], return_inverse=True)
    labels = np.asarray([row["harmful"] for row in rows], dtype=int)
    group_labels = np.zeros(int(row_groups.max()) + 1, dtype=int)
    np.maximum.at(group_labels, row_groups, labels)
    if min(int(group_labels.sum()), int((group_labels == 0).sum())) < FOLDS:
        raise ValueError(f"Need at least {FOLDS} distinct prompts in each event stratum.")
    designs = {
        name: np.asarray([[row[field] for field in fields] for row in rows])
        for name, fields in FEATURES.items()
    }
    deltas = {pair: [] for pair in COMPARISONS}
    for split_seed in range(seed, seed + split_repeats):
        scores, counts = cross_validate(designs, labels, row_groups, group_labels, split_seed)
        performance = {name: metrics(labels, values) for name, values in scores.items()}
        if split_seed == seed:
            primary_scores, primary_counts, primary_performance = scores, counts, performance
        for baseline, augmented in COMPARISONS:
            deltas[baseline, augmented].append({
                metric: value - performance[baseline][metric]
                for metric, value in performance[augmented].items()
            })
    comparisons = []
    for baseline, augmented in COMPARISONS:
        differences = deltas[baseline, augmented]
        repeated = {}
        for metric in differences[0]:
            values = [difference[metric] for difference in differences]
            repeated[metric] = {
                "mean": float(np.mean(values)), "min": min(values), "max": max(values),
                "positive_splits": sum(value > 0 for value in values),
            }
        comparisons.append({
            "baseline": baseline, "augmented": augmented,
            "paired_bootstrap": paired_bootstrap(
                rows, primary_scores[baseline], primary_scores[augmented], bootstrap_repeats, seed,
            ),
            "repeated_split_delta": repeated,
        })
    return {
        "evaluation": {
            "protocol": "stratified five-fold cross-validation grouped by prompt",
            "seed": seed, "split_repeats": split_repeats, "bootstrap_repeats": bootstrap_repeats,
            "bootstrap_unit": "prompt", "primary_fold_counts": primary_counts,
        },
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "classifier_features": FEATURES,
        "primary_performance": primary_performance,
        "comparisons": comparisons,
    }
