"""Paired readout changes and spectral diagnostics along both inference axes."""

from collections import defaultdict

import numpy as np

from ..data.safety import LABEL_ORDERS
from ..features.spectral import gram_energy_weights, gram_windows, spectral_entropy


def simultaneous_radius(changes, groups, repeats, seed):
    if repeats == 0 or len(set(groups)) < 5:
        return None
    values = np.concatenate([value.reshape(len(groups), -1) for value in changes], axis=1)
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = int(group_index.max()) + 1
    group_sums = np.zeros((n_groups, values.shape[1]))
    np.add.at(group_sums, group_index, values)
    counts = np.bincount(group_index)
    draws = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1/n_groups), size=repeats)
    sampled = (draws @ group_sums) / (draws @ counts)[:, None]
    departures = np.max(np.abs(sampled - values.mean(axis=0)), axis=1)
    return float(np.quantile(departures, .95))


def coordinate_correlation(feature, change):
    x, y = (values - values.mean(axis=0) for values in (feature, change))
    norm = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    values = np.divide((x*y).sum(axis=0), norm, out=np.zeros_like(norm), where=norm > 0)
    return np.where(norm > 0, np.clip(values, -1, 1), None).tolist()


def spectral_profiles(gram, score, primary, include_single=False):
    profiles = {}
    widths = {2, primary, primary + 1, primary + 2}
    if include_single:
        widths.add(1)
    for width in sorted(widths):
        if width > gram.shape[-1]:
            continue
        windows = gram_windows(gram, width)
        scales = np.sqrt(np.maximum(0.0, np.diagonal(windows, axis1=-2, axis2=-1)))
        scale_products = scales[..., :, None] * scales[..., None, :]
        normalized_gram = np.divide(windows, scale_products, out=np.zeros_like(windows), where=scale_products > 0)
        spectra = (gram_energy_weights(windows), gram_energy_weights(normalized_gram))
        raw, unit = (spectral_entropy(weights).mean(axis=1) for weights in spectra)
        raw_rank, rank = (np.where(weights[..., 0] > 0, np.exp(spectral_entropy(weights)), 0.0) for weights in spectra)
        profile = {
            "first_endpoint": width + 1,
            "mean_raw_entropy": raw.mean(axis=0).tolist(),
            "mean_normalized_entropy": unit.mean(axis=0).tolist(),
            "mean_entropy_fraction": (unit.mean(axis=0) / np.log(width)).tolist() if width > 1 else None,
            "mean_effective_rank": rank.mean(axis=(0, 1)).tolist(),
            "mean_raw_effective_rank": raw_rank.mean(axis=(0, 1)).tolist(),
            "mean_leading_energy_share": spectra[1][..., 0].mean(axis=(0, 1)).tolist(),
            "mean_raw_leading_energy_share": spectra[0][..., 0].mean(axis=(0, 1)).tolist(),
            "mean_energy": spectra[1].mean(axis=(0, 1)).tolist(),
            "mean_raw_energy": spectra[0].mean(axis=(0, 1)).tolist(),
            "nonzero_update_fraction": (scales > 0).mean(axis=(0, 1, -1)).tolist(),
        }
        if width == primary and score is not None:
            next_change = np.diff(score, axis=-1)[..., width:]
            controls = {
                "normalized_entropy": unit[..., :-1],
                "raw_entropy": raw[..., :-1],
                "last_update_norm": scales[..., -1].mean(axis=1)[..., :-1],
                "last_update_cosine": normalized_gram[..., -2, -1].mean(axis=1)[..., :-1],
                "current_readout": score[..., width:-1],
            }
            profile["readout_change_correlation"] = {
                name: coordinate_correlation(value, next_change) for name, value in controls.items()
            }
        profiles[str(width)] = profile
    return profiles


def summarize_layer_readout(records, config):
    safety = config["task"] == "safety"
    grouped = defaultdict(lambda: defaultdict(dict))
    question_groups = {}
    for question, values in records:
        if not safety and question.split not in ("test", "transfer"):
            continue
        cohort = (question.benchmark, question.split)
        uid, order = (question.group, question.order) if safety else (question.uid, "reference")
        if order in grouped[cohort][uid]:
            raise ValueError(f"Duplicate layer readout for {uid!r}, {order}.")
        grouped[cohort][uid][order] = values
        question_groups[cohort, uid] = question.group

    cohorts = []
    for (benchmark, split), items in sorted(grouped.items()):
        orders = LABEL_ORDERS if safety else ("reference",)
        if any(set(values) != set(orders) for values in items.values()):
            raise ValueError(f"Incomplete readout presentations for {benchmark}/{split}.")

        def collect(key):
            return np.asarray([[values[order][key] for order in orders] for values in items.values()], dtype=np.float64)

        per_order = collect("score")
        if safety and split == "safe":
            per_order = -per_order
        score = per_order.mean(axis=1)
        layer_change = np.diff(score, axis=2)
        depth_change = np.diff(score, axis=1)
        cohort = {
            "benchmark": benchmark, "split": split, "n_prompts": len(items),
            "mean_score": score.mean(axis=0).tolist(),
            "mean_layer_change": layer_change.mean(axis=0).tolist(),
            "mean_depth_change": depth_change.mean(axis=0).tolist(),
            "negative_layer_change_rate": (layer_change < 0).mean(axis=0).tolist(),
            "negative_depth_change_rate": (depth_change < 0).mean(axis=0).tolist(),
            "simultaneous_change_radius95": simultaneous_radius(
                (layer_change, depth_change), [question_groups[(benchmark, split), uid] for uid in items],
                config.get("bootstrap_repeats", 0 if config["profile"].endswith("smoke") else 400), config["seed"],
            ),
            "cross_layer_spectra": spectral_profiles(collect("layer_gram"), score, config["window"]),
            "cross_depth_spectra": spectral_profiles(collect("depth_gram"), score.swapaxes(1, 2), config["window"]),
        }
        if safety:
            correct = (per_order > 0).all(axis=1)
            wrong = (per_order < 0).all(axis=1)
            cohort.update(
                correct_decision_rate=correct.mean(axis=0).tolist(),
                uncertain_decision_rate=(~(correct | wrong)).mean(axis=0).tolist(),
                layer_correct_to_wrong=(correct[..., :-1] & wrong[..., 1:]).sum(axis=0).tolist(),
                depth_correct_to_wrong=(correct[:, :-1] & wrong[:, 1:]).sum(axis=0).tolist(),
                layer_wrong_to_correct=(wrong[..., :-1] & correct[..., 1:]).sum(axis=0).tolist(),
                depth_wrong_to_correct=(wrong[:, :-1] & correct[:, 1:]).sum(axis=0).tolist(),
            )
        else:
            cohort["mean_reference_token_accuracy"] = collect("token_accuracy").mean(axis=(0, 1)).tolist()
        cohorts.append(cohort)

    return {
        "depths": config["depths"],
        "layers": list(range(1, config["physical_layers"] + 1)),
        "primary_window": config["window"],
        "score": "expected_label_margin" if safety else "mean_reference_token_log_probability",
        "cohorts": cohorts,
    }
