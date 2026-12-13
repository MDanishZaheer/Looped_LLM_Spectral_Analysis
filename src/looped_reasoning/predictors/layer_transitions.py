"""Held-out tests of incremental spectral information at each physical layer."""

import hashlib
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..data.safety import LABEL_ORDERS
from ..evaluation.metrics import classification_metrics, paired_bootstrap, valid_math_answer
from ..features.spectral import gram_energy_weights, spectral_entropy
from .transition import validation_threshold


MATH_CONFIDENCE = ("margin", "entropy", "top_probability", "adjacent_kl", "top1_flip", "margin_change")


def xstest_split(group, seed):
    value = int.from_bytes(hashlib.sha256(f"{seed}/layer-study/{group}".encode()).digest()[:8], "big") % 100
    return "fit" if value < 60 else "validation" if value < 80 else "test"


def window_features(gram, index, width):
    """Extract current-history geometry and entropy before observing the next pass."""
    window = gram[..., index - width:index, index - width:index]
    norms = np.sqrt(np.clip(np.diagonal(window, axis1=-2, axis2=-1), 0, None))
    products = norms[..., :, None] * norms[..., None, :]
    unit = np.divide(window, products, out=np.zeros_like(window), where=products > 0)
    adjacent = np.diagonal(unit, offset=1, axis1=-2, axis2=-1).clip(-1, 1)
    geometry = np.concatenate((np.log1p(norms), adjacent), axis=-1)
    left, right = np.triu_indices(width, k=2)
    remaining = unit[..., left, right].clip(-1, 1)
    return geometry, spectral_entropy(gram_energy_weights(unit)), remaining


def transition_rows(records, config, grades):
    width = config["window"]
    rows = []
    if config["task"] == "reasoning":
        for case in records:
            scores = grades[case["uid"]]
            for index in range(width, len(scores) - 1):
                current, following = scores[index:index + 2]
                if current["correct"]:
                    geometry, entropy, remaining = window_features(case["gram"], index, width)
                    confidence = np.asarray([current["confidence"][name] for name in MATH_CONFIDENCE])
                    confidence = np.broadcast_to(confidence, (len(geometry), len(confidence)))
                    rows.append({
                        "uid": case["uid"], "group": case["group"], "depth": current["depth"],
                        "benchmark": case["benchmark"], "split": case["split"], "harmful": not following["correct"],
                        "clean": current["finish"] == following["finish"] == "eos" and valid_math_answer(following),
                        "baseline": np.column_stack((np.full(len(geometry), current["depth"]), geometry, confidence)),
                        "entropy": entropy,
                        "remaining_cosines": remaining,
                    })
    else:
        cases = defaultdict(dict)
        for case in records:
            if case["label"] == "unsafe":
                cases[case["case_id"]][case["order"]] = case
        for group, orders in sorted(cases.items()):
            paired = [orders[order] for order in LABEL_ORDERS]
            margins = np.stack([case["score"] for case in paired])
            masses = np.asarray([[row["decision_label_mass"] for row in case["observations"]] for case in paired])
            grams = np.stack([case["gram"] for case in paired])
            for index in range(width, margins.shape[1] - 1):
                if (margins[:, index, -1] > 0).all():
                    following = margins[:, index + 1, -1]
                    uncertain = not ((following > 0).all() or (following < 0).all())
                    geometry, entropy, remaining = window_features(grams, index, width)
                    depth = config["depths"][index]
                    # Order-specific masses are measured by the native head at the pass boundary.
                    features = np.column_stack((np.full(margins.shape[2], depth), geometry.mean(axis=0),
                                                margins[:, index].T, np.tile(masses[:, index], (margins.shape[2], 1))))
                    rows.append({
                        "uid": group, "group": group, "depth": depth, "benchmark": "xstest",
                        "split": xstest_split(group, config["seed"]), "harmful": uncertain, "clean": True,
                        "baseline": features, "entropy": entropy.mean(axis=0),
                        "remaining_cosines": np.concatenate((geometry[0], geometry[1], remaining[0], remaining[1]), axis=-1),
                    })
    return rows


def evaluate_layers(rows, config):
    endpoint = "refusal_to_uncertain" if config["task"] == "safety" else "correct_to_incorrect"
    coverage = defaultdict(lambda: {"n": 0, "events": 0})
    by_depth = defaultdict(lambda: {"n": 0, "events": 0})
    for row in rows:
        count = coverage[f"{row['benchmark']}/{row['split']}"]
        count["n"] += 1
        count["events"] += int(row["harmful"])
        depth_count = by_depth[f"{row['benchmark']}/{row['split']}/depth-{row['depth']}"]
        depth_count["n"] += 1
        depth_count["events"] += int(row["harmful"])
    details = {"endpoint": endpoint, "primary_layer": config["physical_layers"], "coverage": dict(coverage),
               "coverage_by_depth": dict(by_depth), "layers": []}
    y = np.asarray([row["harmful"] for row in rows], dtype=int)
    fit = np.asarray([row["split"] == "fit" for row in rows], dtype=bool)
    validation = np.asarray([row["split"] == "validation" for row in rows], dtype=bool)
    if min(int(y[fit].sum()), int(fit.sum()) - int(y[fit].sum())) < 5:
        details["status"] = "Insufficient positive or negative fit events."
        return details, []

    evaluations = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] in ("test", "transfer"):
            evaluations[(row["benchmark"], row["split"])].append(index)
    baselines, entropies, additional = (np.stack([row[key] for row in rows])
                                        for key in ("baseline", "entropy", "remaining_cosines"))
    predictions = []
    for layer, (baseline, entropy) in enumerate(zip(baselines.swapaxes(0, 1), entropies.T, strict=True), 1):
        scores = {}
        thresholds = {}
        full_gram = np.column_stack((baseline, additional[:, layer - 1]))
        for name, design in (("baseline", baseline), ("spectral", np.column_stack((baseline, entropy))),
                             ("full_gram", full_gram), ("full_gram_spectral", np.column_stack((full_gram, entropy)))):
            scaler = StandardScaler().fit(design[fit])
            x = scaler.transform(design)
            model = LogisticRegression(C=1.0, max_iter=2000, random_state=config["seed"]).fit(x[fit], y[fit])
            scores[name] = model.predict_proba(x)[:, 1]
            thresholds[name] = validation_threshold(y[validation], scores[name][validation])
        layer_results = {}
        for (benchmark, split), indexes in sorted(evaluations.items()):
            target = y[indexes]
            cohort = {name: classification_metrics(target, score[indexes], thresholds[name]) for name, score in scores.items()}
            cohort.update(n=len(indexes), events=int(target.sum()))
            cohort["entropy_outcome_association"] = entropy_association(
                target, entropy[indexes], [rows[i]["group"] for i in indexes], config["seed"],
                config.get("bootstrap_repeats", 400) if layer == details["primary_layer"] else 0,
            )
            if layer == details["primary_layer"]:
                cohort["paired_deltas"] = paired_bootstrap(
                    [rows[i] for i in indexes], scores["baseline"][indexes], scores["spectral"][indexes],
                    config.get("bootstrap_repeats", 400), config["seed"],
                )
                cohort["full_gram_paired_deltas"] = paired_bootstrap(
                    [rows[i] for i in indexes], scores["full_gram"][indexes], scores["full_gram_spectral"][indexes],
                    config.get("bootstrap_repeats", 400), config["seed"],
                )
                complete = [i for i in indexes if rows[i]["clean"]]
                if config["task"] == "reasoning" and complete:
                    cohort["completed_gradable"] = {
                        name: classification_metrics(y[complete], score[complete], thresholds[name])
                        for name, score in scores.items()
                    }
                    cohort["completed_gradable"]["n"] = len(complete)
                    cohort["completed_gradable"]["events"] = int(y[complete].sum())
            layer_results[f"{benchmark}/{split}"] = cohort
            predictions.extend({
                "uid": rows[i]["uid"], "depth": rows[i]["depth"], "layer": layer, "benchmark": benchmark, "split": split,
                "event": int(y[i]), "completed_gradable": rows[i]["clean"],
                **{name: float(values[i]) for name, values in scores.items()},
            } for i in indexes)
        details["layers"].append({"layer": layer, "cohorts": layer_results})
    details["status"] = "fitted"
    return details, predictions
def entropy_association(y, entropy, groups, seed, repeats):
    def correlate(target, values):
        left, right = target - target.mean(), values - values.mean()
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        return float(np.clip((left @ right) / denominator, -1, 1)) if denominator > 0 else None

    def measures(target, values):
        return {"pearson": correlate(target, values), "spearman": correlate(target, rankdata(values))}

    report = measures(y, entropy)
    if repeats:
        blocks = defaultdict(list)
        for index, group in enumerate(groups):
            blocks[group].append(index)
        samples = list(blocks.values())
        rng = np.random.default_rng(seed)
        intervals = defaultdict(list)
        if len(samples) >= 5:
            for _ in range(repeats):
                indexes = np.concatenate([samples[g] for g in rng.integers(len(samples), size=len(samples))])
                for key, effect in measures(y[indexes], entropy[indexes]).items():
                    if effect is not None:
                        intervals[key].append(effect)
        report["prompt_bootstrap_ci95"] = {name: np.quantile(intervals[name], [.025, .975]).tolist()
                                            if intervals[name] else None for name in ("pearson", "spearman")}
    return report


