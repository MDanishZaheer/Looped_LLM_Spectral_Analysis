"""Replay a fixed completion and measure its uncentered token-state spectrum."""

import numpy as np
import torch

from .layers import observe_prompt_layers
from .ouro import causal_padding_mask


def singular_value_effective_rank(eigenvalues):
    """LTO effective rank from singular values, the square roots of Gram eigenvalues."""
    singular_values = eigenvalues.sqrt()
    weights = singular_values / singular_values.sum(dim=-1, keepdim=True)
    return (-torch.special.xlogy(weights, weights).sum(dim=-1)).exp()


@torch.inference_mode()
def replay_state_entropy(runner, prompt_ids, completion_ids, depths, physical_layers, *, include_rank=False):
    """Return entropy on the depth-by-layer grid and optionally the LTO effective rank."""
    if not prompt_ids or not completion_ids or physical_layers != runner.core.config.num_hidden_layers:
        raise ValueError("Replay needs nonempty tokens and the model's full layer stack.")
    ids = torch.tensor([prompt_ids + completion_ids], dtype=torch.long, device=runner.device)
    mask = torch.ones_like(ids)
    positions = torch.arange(ids.shape[1], device=runner.device).unsqueeze(0)
    depth_index = {depth: index for index, depth in enumerate(depths)}
    entropy = torch.empty((len(depths), physical_layers), dtype=torch.float64, device=runner.device)
    ranks = torch.empty_like(entropy) if include_rank else None
    pending = []

    def measure_pending():
        # Limit the eigensolver workspace even for answers near the Thinking cap.
        grams = torch.stack([gram for _, _, gram in pending])
        eigenvalues = torch.linalg.eigvalsh(grams).clamp_min(0).double()
        total = eigenvalues.sum(dim=-1, keepdim=True)
        shares = eigenvalues / total
        scores = -torch.special.xlogy(shares, shares).sum(dim=-1)
        for (depth, layer, _), score in zip(pending, scores, strict=True):
            entropy[depth_index[depth], layer] = score
        if ranks is not None:
            for (depth, layer, _), rank in zip(pending, singular_value_effective_rank(eigenvalues), strict=True):
                ranks[depth_index[depth], layer] = rank
        pending.clear()

    def capture(layer, depth, hidden):
        # Use the shared exit RMSNorm at intermediate layers as well.
        span = runner.core.norm(hidden[0, len(prompt_ids):]).float()
        pending.append((depth, layer, span @ span.T))
        if len(pending) == 8:
            measure_pending()

    runner.set_depth(max(depths))
    with observe_prompt_layers(runner.core, depths, capture):
        _, loop_states, _ = runner.core(
            input_ids=ids, position_ids=positions, use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, ids.shape[1])},
        )
    if pending:
        measure_pending()
    if len(loop_states) != max(depths):
        raise RuntimeError("Replay returned the wrong number of recurrent passes.")
    scores = entropy.cpu().numpy()
    if not np.isfinite(scores).all() or (scores < -1e-9).any():
        raise FloatingPointError("Replay produced an invalid state entropy.")
    if ranks is not None:
        effective_rank = ranks.cpu().numpy()
        if not np.isfinite(effective_rank).all() or (effective_rank < 1).any():
            raise FloatingPointError("Replay produced an invalid effective rank.")
        return scores, effective_rank
    return scores
