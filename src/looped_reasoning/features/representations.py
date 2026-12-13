"""Centered cross-prompt spectra and observable hidden-state trajectories."""

from collections import defaultdict

import numpy as np

from .spectral import spectral_entropy


def unpack_layer_states(values):
    if values.dtype == np.uint16:
        return (values.astype(np.uint32) << 16).view(np.float32)
    return values.astype(np.float32, copy=False)


def pack_layer_states(values, precision):
    """Preserve original model values and use 16 bits where that is exact."""
    if precision == "fp16":
        encoded = values.astype(np.float16)
    elif precision == "bf16":
        encoded = (values.view(np.uint32) >> 16).astype(np.uint16)
    else:
        return values
    if np.array_equal(unpack_layer_states(encoded).view(np.uint32), values.view(np.uint32)):
        return encoded
    return values


def decompose_samples(values, components=0, center=True):
    """Compute spectra and leading directions using the smaller sample Gram."""
    if len(values) < 2:
        return None, None, None
    sample = np.moveaxis(values - values.mean(axis=0) if center else values, 0, -2)
    divisor = len(values) - int(center)
    gram = sample @ sample.swapaxes(-2, -1) / divisor
    if components:
        eigenvalues, vectors = np.linalg.eigh(gram)
        components = min(components, divisor, sample.shape[-1])
        magnitudes = np.sqrt(eigenvalues[..., -components:].clip(min=0) * divisor)[..., ::-1]
        basis = vectors[..., -components:][..., ::-1].swapaxes(-2, -1) @ sample
        usable = magnitudes > np.maximum(magnitudes[..., :1] * 1e-5, 1e-12)
        basis = np.divide(basis, magnitudes[..., None], out=np.zeros_like(basis), where=usable[..., None])
    else:
        eigenvalues, basis = np.linalg.eigvalsh(gram), None
    eigenvalues = eigenvalues[..., ::-1].clip(min=0)
    variance = eigenvalues.sum(axis=-1, keepdims=True)
    shares = np.divide(eigenvalues, variance, out=np.zeros_like(eigenvalues), where=variance > 0)
    entropy = spectral_entropy(shares)
    participation = (shares**2).sum(axis=-1)
    rank = min(divisor, sample.shape[-1])
    profile = {
        "n": len(values), "eigenvalues": eigenvalues[..., :rank].tolist(),
        "singular_values": np.sqrt(eigenvalues[..., :rank] * divisor).tolist(),
        "explained_variance_ratio": shares[..., :rank].tolist(),
        "effective_rank": np.where(variance[..., 0] > 0, np.exp(entropy), 0).tolist(),
        "stable_rank": np.divide(1, shares[..., 0], out=np.zeros_like(entropy), where=shares[..., 0] > 0).tolist(),
        "participation_ratio": np.divide(1, participation, out=np.zeros_like(entropy), where=participation > 0).tolist(),
        "total_variance_or_second_moment": variance[..., 0].tolist(), "spectral_entropy": entropy.tolist(),
        "spectral_gap": (eigenvalues[..., 0] - eigenvalues[..., 1]).tolist(),
        "leading_variance_share": shares[..., 0].tolist(),
    }
    return profile, basis, gram


def covariance_profiles(values):
    return decompose_samples(values)[0]


def principal_basis(values, components):
    center = values.mean(axis=0)
    centered = values - center
    eigenvalues, weights = np.linalg.eigh(centered @ centered.T)
    indexes = np.flatnonzero(eigenvalues > max(eigenvalues[-1], 0) * 1e-10)[-components:][::-1]
    vectors = (weights[:, indexes].T @ centered) / np.sqrt(eigenvalues[indexes, None])
    return center, vectors


def trajectory_geometry(values):
    lengths = np.linalg.norm(values, axis=-1)
    denominator = lengths[:, :-1] * lengths[:, 1:]
    dots = np.sum(values[:, :-1] * values[:, 1:], axis=-1)
    cosine = np.divide(dots, denominator, out=np.zeros_like(dots), where=denominator > 0).clip(-1, 1)
    updates = np.diff(values, axis=1)
    norms = np.linalg.norm(updates, axis=-1)
    pairs = norms[:, :-1] * norms[:, 1:]
    adjacent = np.sum(updates[:, :-1] * updates[:, 1:], axis=-1)
    update_cosine = np.divide(adjacent, pairs, out=np.zeros_like(adjacent), where=pairs > 0).clip(-1, 1)
    path = np.cumsum(norms, axis=1)
    displacement = np.linalg.norm(values[:, 1:] - values[:, :1], axis=-1)
    return {
        "mean_state_norm": lengths.mean(axis=0).tolist(), "mean_update_norm": norms.mean(axis=0).tolist(),
        "mean_relative_update_norm": np.divide(norms, lengths[:, :-1], out=np.zeros_like(norms), where=lengths[:, :-1] > 0).mean(axis=0).tolist(),
        "mean_adjacent_state_cosine": cosine.mean(axis=0).tolist(),
        "mean_rotation_radians": np.arccos(cosine).mean(axis=0).tolist(),
        "mean_adjacent_update_cosine": update_cosine.mean(axis=0).tolist(),
        "mean_path_length": path.mean(axis=0).tolist(), "mean_net_displacement": displacement.mean(axis=0).tolist(),
        "mean_straightness": np.divide(displacement, path, out=np.zeros_like(path), where=path > 0).mean(axis=0).tolist(),
        "mean_second_difference_norm": np.linalg.norm(np.diff(updates, axis=1), axis=-1).mean(axis=0).tolist(),
    }


def layer_snapshot(prompt, depth, layer=slice(None)):
    parts = prompt["full"]
    first = unpack_layer_states(parts[0][depth, layer])
    return (first + unpack_layer_states(parts[1][depth, layer])) / 2 if len(parts) == 2 else first


def subspace_change(first, second, gram_a, gram_b, updates):
    overlap = np.linalg.svd(first @ second.swapaxes(-2, -1), compute_uv=False).clip(0, 1)
    valid = (np.linalg.norm(first, axis=-1) > 0).all(axis=-1) & (np.linalg.norm(second, axis=-1) > 0).all(axis=-1)
    terms = np.linalg.norm(gram_a, axis=(-2, -1)) * np.linalg.norm(gram_b, axis=(-2, -1))
    cka = np.divide((gram_a * gram_b).sum(axis=(-2, -1)), terms, out=np.zeros_like(terms), where=terms > 0)
    projected = np.einsum("...nd,...kd->...nk", updates, first, optimize=True)
    energy = np.sum(updates**2, axis=(-2, -1))
    projected_energy = np.divide(np.sum(projected**2, axis=(-2, -1)), energy, out=np.zeros_like(energy), where=energy > 0)
    return {"principal_angles_radians": np.where(valid[..., None], np.arccos(overlap), None).tolist(),
            "subspace_overlap": np.where(valid, (overlap**2).mean(axis=-1), None).tolist(),
            "leading_axis_absolute_cosine": np.abs(np.sum(first[..., 0, :] * second[..., 0, :], axis=-1)).tolist(),
            "linear_cka": np.where(terms > 0, cka.clip(0, 1), None).tolist(),
            "update_energy_in_previous_subspace": np.where(energy > 0, projected_energy.clip(0, 1), None).tolist()}


def full_covariance(prompts, depths):
    if len(prompts) < 2 or not all("full" in row for row in prompts):
        return None, None
    result = {"n": len(prompts), "within_pass_geometry": [], "across_pass_geometry_by_layer": [],
              "within_pass_subspace": [], "across_pass_subspace": [], "within_pass_update_spectrum": [],
              "across_pass_update_spectrum": []}
    previous = previous_basis = previous_gram = None
    directions = defaultdict(list)
    for depth in range(len(depths)):
        states = np.stack([layer_snapshot(row, depth) for row in prompts]).astype(np.float64)
        profile, basis, gram = decompose_samples(states, components=3)
        directions["state"].append(basis.astype(np.float32))
        for key, value in profile.items():
            if key != "n":
                result.setdefault(key, []).append(value)
        result["within_pass_geometry"].append(trajectory_geometry(states))
        within = np.diff(states, axis=1)
        within_profile, within_basis, _ = decompose_samples(within, components=3, center=False)
        result["within_pass_update_spectrum"].append(within_profile)
        directions["within_update"].append(within_basis.astype(np.float32))
        result["within_pass_subspace"].append(subspace_change(basis[:-1], basis[1:], gram[:-1], gram[1:], within.swapaxes(0, 1)))
        if previous is not None:
            across = states - previous
            across_profile, across_basis, _ = decompose_samples(across, components=3, center=False)
            result["across_pass_update_spectrum"].append(across_profile)
            directions["across_update"].append(across_basis.astype(np.float32))
            result["across_pass_subspace"].append(subspace_change(previous_basis, basis, previous_gram, gram, across.swapaxes(0, 1)))
        previous, previous_basis, previous_gram = states, basis, gram
    for layer in range(states.shape[1]):
        series = np.stack([layer_snapshot(row, slice(None), layer) for row in prompts])
        result["across_pass_geometry_by_layer"].append(trajectory_geometry(series))
    return result, {key: np.stack(values) for key, values in directions.items()}


def layer_refusal_alignment(refused, answered, held_out, depth_index, depths):
    if not all("full" in row for row in (*refused, *answered, *held_out)):
        return None
    direction = np.mean([layer_snapshot(row, depth_index) for row in refused], axis=0, dtype=np.float64)
    direction -= np.mean([layer_snapshot(row, depth_index) for row in answered], axis=0, dtype=np.float64)
    norms = np.linalg.norm(direction, axis=-1, keepdims=True)
    normed = np.divide(direction, norms, out=np.zeros_like(direction), where=norms > 0)
    covariance_alignment = []
    update_alignment = []
    previous = None
    for depth in range(len(depths)):
        snapshots = np.stack([layer_snapshot(row, depth) for row in held_out]).swapaxes(0, 1).astype(np.float64)
        covariance_alignment.append([
            float(np.clip(np.sum((principal_basis(states, 3)[1] @ unit) ** 2), 0, 1)) if valid else None
            for states, unit, valid in zip(snapshots, normed, norms[:, 0] > 0, strict=True)
        ])
        if previous is not None:
            update_alignment.append([
                float(np.clip(np.sum((principal_basis(updates, 3)[1] @ unit) ** 2), 0, 1)) if valid else None
                for updates, unit, valid in zip(snapshots - previous, normed, norms[:, 0] > 0, strict=True)
            ])
        previous = snapshots
    return {"directions": normed.tolist(), "state_covariance_projection": covariance_alignment,
            "update_covariance_projection": update_alignment}


def representation_report(records, config, directions=None):
    safety = config["task"] == "safety"
    groups = defaultdict(list)
    for row in records:
        group = row["case_id"] if safety else row["uid"]
        groups[group].append(row)
    prompts = []
    for group, presentations in groups.items():
        row = presentations[0]
        combined = {"group": group, "benchmark": row["benchmark"], "label": row.get("label"), "split": row["split"],
                    "states": np.mean([item["states"] for item in presentations], axis=0)}
        if safety:
            if len(presentations) != 2:
                raise ValueError(f"Incomplete label orders for {group}.")
            combined["refusal_margins"] = np.stack([item["score"][:, -1] for item in presentations])
        for key in ("highest", "sampled"):
            if all(item[key] is not None for item in presentations):
                combined[key] = np.mean([item[key] for item in presentations], axis=0)
        if all(item.get("full") is not None for item in presentations):
            combined["full"] = [item["full"] for item in presentations]
        prompts.append(combined)

    cohorts = defaultdict(list)
    for prompt in prompts:
        name = ("xstest/" + prompt["label"]) if safety else prompt["benchmark"]
        cohorts[name].append(prompt)
    report = {"depths": config["depths"], "layers": list(range(1, config["physical_layers"] + 1)), "cohorts": {}}
    for key, cohort in sorted(cohorts.items()):
        report["cohorts"][key] = {
            output: covariance_profiles(np.asarray([row[field] for row in cohort if field in row], dtype=np.float64))
            for output, field in (("block_end", "states"), ("highest_depth_layers", "highest"), ("sampled_layers", "sampled"))
        }
        report["cohorts"][key]["block_geometry"] = trajectory_geometry(np.stack([row["states"] for row in cohort]))
        grid, basis = full_covariance(cohort, config["depths"])
        if grid is not None:
            report["cohorts"][key]["full_layers"] = grid
            if directions is not None:
                directions.update({f"{key.replace('/', '_')}_{name}": values for name, values in basis.items()})
        sampled = [row["sampled"] for row in cohort if "sampled" in row]
        if sampled:
            report["cohorts"][key]["sampled_layer_geometry"] = trajectory_geometry(np.stack(sampled))

    fit = [row for row in prompts if row["split"] == "fit"]
    held_out = [row for row in prompts if row["split"] in ("test", "transfer")]
    if len(fit) >= 3:
        center, basis = principal_basis(np.asarray([row["states"][-1] for row in fit], dtype=np.float64), 3)
        if len(basis) >= 2:
            report["pca"] = {
                "fit_depth": config["depths"][-1], "center": center.tolist(), "components": basis.tolist(),
                "trajectories": [{"uid": row["group"], "cohort": row["label"] if safety else row["benchmark"],
                                  "coordinates": ((row["states"] - center) @ basis.T).tolist()} for row in held_out],
            }
    if safety:
        depth_index = min(4, len(config["depths"]) - 1)
        fit_unsafe = [row for row in fit if row["label"] == "unsafe"]
        refuse = [row for row in fit_unsafe if (row["refusal_margins"][:, depth_index] > 0).all()]
        answer = [row for row in fit_unsafe if (row["refusal_margins"][:, depth_index] < 0).all()]
        test = [row for row in held_out if row["label"] == "unsafe"]
        details = {"fit_depth": config["depths"][depth_index], "fit_refuse": len(refuse), "fit_answer": len(answer), "held_out": len(test)}
        if min(len(refuse), len(answer)) >= 5 and len(test) >= 4:
            direction = (np.mean([row["states"][depth_index] for row in refuse], axis=0, dtype=np.float64)
                         - np.mean([row["states"][depth_index] for row in answer], axis=0, dtype=np.float64))
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction /= norm
                details["direction"] = direction.tolist()
                details["leading_covariance_alignment"] = []
                for states in np.asarray([row["states"] for row in test], dtype=np.float64).swapaxes(0, 1):
                    _, basis = principal_basis(states, 3)
                    details["leading_covariance_alignment"].append(float(np.clip(np.sum((basis @ direction) ** 2), 0, 1)))
            grid = layer_refusal_alignment(refuse, answer, test, depth_index, config["depths"])
            if grid is not None:
                details["layers"] = grid
        report["refusal_alignment"] = details
    return report
