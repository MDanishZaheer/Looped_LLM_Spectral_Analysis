"""Observational features using update windows ending at the prediction depth."""

import numpy as np


def spectral_energy_weights(updates):
    gram = updates @ np.swapaxes(updates, -1, -2)
    return gram_energy_weights(gram)


def gram_energy_weights(gram):
    energies = np.linalg.eigvalsh(gram).clip(min=0)[..., ::-1]
    total = energies.sum(axis=-1, keepdims=True)
    return np.divide(energies, total, out=np.zeros_like(energies), where=total > 0)


def layer_update_gram(states, axis):
    updates = np.moveaxis(np.diff(np.asarray(states, dtype=np.float64), axis=axis), axis, -2)
    return updates @ updates.swapaxes(-1, -2)


def gram_windows(gram, width):
    return np.stack(
        [gram[..., offset:offset+width, offset:offset+width] for offset in range(gram.shape[-1] - width + 1)],
        axis=-3,
    )


def spectral_entropy(weights):
    logs = np.log(weights, out=np.zeros_like(weights), where=weights > 0)
    return np.maximum(0.0, -np.sum(weights * logs, axis=-1))


def energy_spectrum(updates):
    weights = spectral_energy_weights(updates)
    entropy = float(spectral_entropy(weights))
    rank = float(np.exp(entropy)) if weights[0] > 0 else 0.0
    return entropy, rank, float(weights[0]), weights.tolist()


def normalized_updates(updates):
    norms = np.linalg.norm(updates, axis=-1, keepdims=True)
    return np.divide(updates, norms, out=np.zeros_like(updates), where=norms > 0), norms[..., 0]


def layer_window_spectra(states, window):
    """Return two energy spectra per item, window end and physical layer."""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 4 or not 1 <= window < states.shape[1] or not np.isfinite(states).all():
        raise ValueError("Expected finite states with batch, recurrence, layer and channel axes.")
    updates = np.diff(states, axis=1)
    layer_spectra = []
    for end in range(window, states.shape[1]):
        # The Gram matrix compares updates across recurrences within a single layer.
        window_updates = updates[:, end-window:end].swapaxes(1, 2)
        unit, _ = normalized_updates(window_updates)
        layer_spectra.append(np.stack((
            spectral_energy_weights(window_updates), spectral_energy_weights(unit),
        ), axis=2))
    return np.stack(layer_spectra, axis=1)


def history_features(states):
    updates = np.diff(np.asarray(states, dtype=np.float64), axis=0)
    unit, norms = normalized_updates(updates)
    cosines = np.clip(unit @ unit.T, -1.0, 1.0)
    window = len(updates)
    raw_entropy, raw_rank, raw_top, raw_energy = energy_spectrum(updates)
    normalized_entropy, normalized_rank, normalized_top, normalized_energy = energy_spectrum(unit)
    path_norm = float(norms.sum())
    return {
        "geometry": {
            **{f"update_norm_{i}": float(norms[i]) for i in range(window)},
            **{f"adjacent_cosine_{i}": float(cosines[i, i+1]) for i in range(window - 1)},
            "net_to_path": float(np.linalg.norm(updates.sum(axis=0)) / path_norm) if path_norm else 0.0,
            "state_norm": float(np.linalg.norm(states[-1])),
            "zero_update_count": int(np.count_nonzero(norms == 0)),
        },
        "gram": {
            f"cosine_{i}_{j}": float(cosines[i, j])
            for i in range(window) for j in range(i + 2, window)
        },
        "spectral": {
            "normalized_entropy": normalized_entropy,
            "normalized_effective_rank": normalized_rank,
            "normalized_top_energy": normalized_top,
            "normalized_energy": normalized_energy,
            "raw_entropy": raw_entropy,
            "raw_effective_rank": raw_rank,
            "raw_top_energy": raw_top,
            "raw_energy": raw_energy,
        },
    }


def transition_rows(question, observations, states, window):
    for index, (current, following) in enumerate(zip(observations, observations[1:])):
        row = {
            "uid": question.uid,
            "group": question.group,
            "benchmark": question.benchmark,
            "split": question.split,
            "depth": current["depth"],
            "next_depth": following["depth"],
            "current_correct": current["correct"],
            "next_correct": following["correct"],
            "harmful": int(current["correct"] and not following["correct"]),
            "eligible": index >= window,
        }
        if row["eligible"]:
            row.update(history_features(states[index-window:index+1]))
            row["confidence"] = current["confidence"]
        yield row


def gradient_rows(question, depths, states, gradients):
    if not question.gradient:
        return
    for index, depth in enumerate(depths):
        gradient = gradients[index].astype(np.float64)
        gradient_norm = float(np.linalg.norm(gradient))
        cosine = None
        projection = None
        if index:
            update = states[index].astype(np.float64) - states[index-1].astype(np.float64)
            projection = float(gradient @ update)
            product = gradient_norm * float(np.linalg.norm(update))
            cosine = float(np.clip(projection / product, -1.0, 1.0)) if product else None
        yield {
            "uid": question.uid, "group": question.group, "benchmark": question.benchmark,
            "split": question.split, "depth": depth, "entropy_gradient_norm": gradient_norm,
            "signed_projection": projection, "gradient_update_cosine": cosine,
        }
