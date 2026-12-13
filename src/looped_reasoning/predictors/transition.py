"""Compare fixed logistic-regression baselines on the same transition rows."""

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

from ..evaluation.metrics import classification_metrics, metric, paired_bootstrap


BASELINE = "depth+geometry+confidence"
SPECTRAL = BASELINE + "+spectral"
METHODS = {
    "depth": (),
    "depth+geometry": ("geometry",),
    "depth+confidence": ("confidence",),
    BASELINE: ("geometry", "confidence"),
    SPECTRAL: ("geometry", "confidence", "normalized_entropy"),
    BASELINE + "+raw_spectral": ("geometry", "confidence", "raw_entropy"),
    BASELINE + "+full_gram": ("geometry", "confidence", "gram"),
}


def feature_row(row, groups):
    features = {"depth": row["depth"]}
    for group in groups:
        if group.endswith("entropy"):
            features[f"spectral.{group}"] = row["spectral"][group]
        else:
            features.update({f"{group}.{key}": value for key, value in row[group].items()})
    return features


def validation_threshold(y, scores):
    if np.unique(y).size < 2:
        return None
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def run_predictors(transitions, protocol, seed, repeats):
    rows = [row for row in transitions if row["eligible"]]
    fit = np.asarray([row["split"] == "fit" for row in rows], dtype=bool)
    validation = np.asarray([row["split"] == "validation" for row in rows], dtype=bool)
    y = np.asarray([row["harmful"] for row in rows], dtype=int)
    coverage = defaultdict(lambda: {"n": 0, "positives": 0})
    for row in rows:
        count = coverage[f"{row['benchmark']}/{row['split']}"]
        count["n"] += 1
        count["positives"] += row["harmful"]
    details = {"coverage": dict(coverage), "models": {}, "paired_deltas": {}}
    if min(int(y[fit].sum()), int(fit.sum()) - int(y[fit].sum())) < 5:
        details["status"] = "Too few fit events in at least one class to fit the predictor comparison."
        return [], [], details

    scores = {}
    summary = []
    predictions = []
    evaluations = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] in ("test", "transfer"):
            evaluations[(row["benchmark"], row["split"])].append(index)

    for method, groups in METHODS.items():
        features = [feature_row(row, groups) for row in rows]
        names = list(features[0])
        x = np.asarray([[feature[name] for name in names] for feature in features], dtype=np.float64)
        scaler = StandardScaler().fit(x[fit])
        design = scaler.transform(x)
        model = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit(design[fit], y[fit])
        scores[method] = model.predict_proba(design)[:, 1]
        threshold = validation_threshold(y[validation], scores[method][validation])
        details["models"][method] = {
            "feature_order": names, "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "validation_threshold": threshold,
        }
        for (benchmark, split), indexes in sorted(evaluations.items()):
            predictions.extend({
                "uid": rows[i]["uid"], "benchmark": benchmark, "split": split, "depth": rows[i]["depth"],
                "method": method, "harmful": int(y[i]), "score": float(scores[method][i]), "threshold": threshold,
            } for i in indexes)
            results = classification_metrics(y[indexes], scores[method][indexes], threshold)
            summary.extend(
                metric(benchmark, split, protocol, name, method, value, len(indexes))
                for name, value in results.items()
            )

    for (benchmark, split), indexes in sorted(evaluations.items()):
        comparison = paired_bootstrap(
            [rows[i] for i in indexes], scores[BASELINE][indexes], scores[SPECTRAL][indexes], repeats, seed,
        )
        details["paired_deltas"][f"{benchmark}/{split}"] = comparison
    details["status"] = "fitted"
    return summary, predictions, details
