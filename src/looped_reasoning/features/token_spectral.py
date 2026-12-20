"""Token-space spectra of hidden-state updates and prompt-level summaries."""

import numpy as np
import torch


FIELDS = ("eigenvalues", "leading_token_loadings", "token_energy", "row_normalized_eigenvalues",
          "mode_1", "mode_2", "mode_3")
SUMMARY_METRICS = ("normalized_entropy", "spectral_entropy", "effective_rank", "stable_rank",
                   "participation_ratio", "leading_share", "spectral_gap", "total_energy", "mean_token_energy",
                   "peak_token_share", "row_normalized_entropy", "row_normalized_effective_rank",
                   "row_normalized_leading_share", "row_normalized_stable_rank", "row_normalized_participation_ratio")
POSITION_BINS = 16


def token_gram(current, previous, mask):
    updates = (current.float() - previous.float()).masked_fill(~mask[..., None], 0)
    return updates @ updates.transpose(-1, -2)


def centered_state_gram(hidden, mask):
    states = hidden.float().masked_fill(~mask[..., None], 0)
    counts = mask.sum(dim=-1).view(-1, 1, 1)
    means = states.sum(dim=-2, keepdim=True) / counts
    centered = (states - means).masked_fill(~mask[..., None], 0)
    return (centered @ centered.transpose(-1, -2)) / (counts - 1).clamp_min(1)


def centered_gram_alignment(first, second):
    """Linear CKA on two centered representations of the same prompt tokens."""
    first, second = first.flatten(-2), second.flatten(-2)
    return torch.nn.functional.cosine_similarity(first, second, dim=-1).clamp(0, 1)


def decompose_token_gram(gram):
    """Return spectra, per-token energy, and the leading three token-space directions."""
    eigenvalues, vectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0)
    largest = eigenvalues[..., -1:]
    # Use the normalized projector when leading modes are tied to numerical precision.
    tied = ((largest - eigenvalues) <= 1e-6 * largest) & (largest > 0)
    loading = (vectors.square() * tied[..., None, :]).sum(dim=-1)
    loading = loading / tied.sum(dim=-1, keepdim=True).clamp_min(1)
    energy = gram.diagonal(dim1=-2, dim2=-1).clamp_min(0)
    inverse_norm = torch.where(energy > 0, energy.clamp_min(torch.finfo(energy.dtype).tiny).rsqrt(), 0)
    normalized_gram = gram * inverse_norm[..., None, :] * inverse_norm[..., :, None]
    normalized_eigenvalues = torch.linalg.eigvalsh(normalized_gram).clamp_min(0).flip(-1)
    mode_count = min(3, eigenvalues.shape[-1])
    modes = vectors[..., -mode_count:].flip(-1).transpose(-1, -2)
    valid = eigenvalues[..., -mode_count:].flip(-1) > largest * 1e-6
    modes = torch.nn.functional.pad(modes * valid[..., None], (0, 0, 0, 3-mode_count))
    primary = torch.stack((eigenvalues.flip(-1), loading, energy, normalized_eigenvalues), dim=-2)
    return torch.cat((primary, modes), dim=-2)


def spectrum_statistics(eigenvalues):
    total = eigenvalues.sum(axis=-1, keepdims=True)
    shares = np.divide(eigenvalues, total, out=np.zeros_like(eigenvalues), where=total > 0)
    entropy = -(shares * np.log(shares, out=np.zeros_like(shares), where=shares > 0)).sum(axis=-1)
    head = shares[..., 0]
    squared_shares = (shares**2).sum(axis=-1)
    return (entropy, np.where(total[..., 0] > 0, np.exp(entropy), 0), head,
            np.divide(1, head, out=np.zeros_like(head), where=head > 0),
            np.divide(1, squared_shares, out=np.zeros_like(head), where=squared_shares > 0))


def prompt_summaries(transitions):
    """Reduce one prompt's depth × layer × field × token results to plot quantities."""
    width = transitions.shape[-1]
    eigenvalues, loadings, energy, normalized, *_ = np.moveaxis(transitions.astype(np.float64), -2, 0)
    total = energy.sum(axis=-1)
    entropy, effective, leading, stable, participation = spectrum_statistics(eigenvalues)
    normalized_entropy, *normalized_ranks = spectrum_statistics(normalized)
    rank_scale = np.log(width) if width > 1 else 1
    gap = eigenvalues[..., 0] - eigenvalues[..., 1] if width > 1 else eigenvalues[..., 0]
    peak = np.divide(energy.max(axis=-1), total, out=np.zeros_like(total), where=total > 0)
    metrics = np.stack((
        entropy / rank_scale, entropy, effective, stable, participation, leading, gap, total, total / width, peak,
        normalized_entropy / rank_scale, *normalized_ranks,
    ), axis=-1)
    energy_share = np.divide(energy, total[..., None], out=np.zeros_like(energy), where=total[..., None] > 0)
    # Spread each token's mass across overlapping relative-position bins. This also
    # handles very short prompts without systematically leaving some bins empty.
    starts = np.arange(width)[:, None] / width
    bins = np.arange(POSITION_BINS)[None, :] / POSITION_BINS
    overlap = np.minimum(starts + 1 / width, bins + 1 / POSITION_BINS) - np.maximum(starts, bins)
    weights = overlap.clip(min=0) * width
    positions = np.stack((energy_share @ weights, loadings @ weights), axis=-2)
    return metrics, positions


def state_subspace_similarity(states):
    """Principal angles and overlap of leading token-space state directions."""
    modes = states[..., 4:7, :].astype(np.float64)
    depth_pairs = modes[:-1], modes[1:]
    layer_pairs = modes[:, :-1], modes[:, 1:]
    return {"across_depths": subspace_similarity(*depth_pairs), "within_depth": subspace_similarity(*layer_pairs)}


def subspace_similarity(first, second):
    shared = first.astype(np.float64) @ np.swapaxes(second.astype(np.float64), -1, -2)
    cosines = np.linalg.svd(shared, compute_uv=False).clip(0, 1)
    rank = np.minimum((np.linalg.norm(first, axis=-1) > .5).sum(-1),
                      (np.linalg.norm(second, axis=-1) > .5).sum(-1))
    valid = np.arange(3) < rank[..., None]
    angles = np.where(valid, np.arccos(cosines), np.nan)
    overlap = np.sum(cosines**2 * valid, axis=-1)
    overlap = np.divide(overlap, rank, out=np.full_like(overlap, np.nan), where=rank > 0)
    return np.concatenate((angles, overlap[..., None]), axis=-1)
