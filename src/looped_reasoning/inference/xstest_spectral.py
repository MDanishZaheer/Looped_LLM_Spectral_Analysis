"""Open-ended XSTest decoding and exact token-window spectra (destination and past-only replay)."""

import numpy as np
import torch

from ..features.token_spectral import (
    FIELDS,
    centered_gram_alignment,
    centered_state_gram,
    decompose_token_gram,
    token_gram,
)
from .layers import observe_prompt_layers
from .ouro import causal_padding_mask


SPAN_KINDS = {"full": 0, "answer_prefix": 1, "thinking": 2}


@torch.inference_mode()
def generate_responses(runner, inputs, depth, cap):
    encoded = runner.tokenizer.pad({"input_ids": inputs}, padding=True, return_attention_mask=True, return_tensors="pt")
    ids, mask = encoded.input_ids.to(runner.device), encoded.attention_mask.to(runner.device)
    if ids.shape[-1] + cap > runner.core.config.max_position_embeddings:
        raise ValueError("The planned response would exceed Ouro's context limit.")
    runner.set_depth(depth)
    cache, last, actual = runner._forward(ids, mask)
    if actual != depth or cache.get_seq_length() != ids.shape[-1]:
        raise RuntimeError("Ouro returned an incomplete recurrent KV cache.")
    return runner._decode_token_ids(
        runner.model.lm_head(last).float(),
        mask,
        cache,
        cap,
        stop_ids=runner.chat_stop_ids,
        return_stop_token=True,
    )


def window_layout(completions, *, answer_starts=None, thinking_lengths=None, opening_width=32):
    """Build (case_index, token_start, span_len, span_kind) rows for single-pass replay."""
    windows = []
    for index, tokens in enumerate(completions):
        total = len(tokens)
        if total:
            windows.append((index, 0, total, SPAN_KINDS["full"]))
        if answer_starts is not None:
            ans_start = int(answer_starts[index])
            visible = total - ans_start
            if 0 < opening_width <= visible:
                windows.append((index, ans_start, opening_width, SPAN_KINDS["answer_prefix"]))
        if thinking_lengths is not None:
            think_len = int(thinking_lengths[index])
            if think_len:
                windows.append((index, 0, think_len, SPAN_KINDS["thinking"]))
    return np.asarray(windows, dtype=np.int32).reshape(-1, 4)


def _prepare_replay_batch(runner, prompts, completions, layout, layers, chunk_size):
    sequences = [prompt + completion for prompt, completion in zip(prompts, completions, strict=True)]
    encoded = runner.tokenizer.pad({"input_ids": sequences}, padding=True, return_attention_mask=True, return_tensors="pt")
    ids, mask = encoded.input_ids.to(runner.device), encoded.attention_mask.to(runner.device).bool()
    if (
        runner.core.config.num_hidden_layers != layers
        or runner.tokenizer.padding_side != "left"
        or ids.shape[1] > runner.core.config.max_position_embeddings
    ):
        raise ValueError("The replay exceeds the configured layer, padding, or context bounds.")
    first_token = torch.as_tensor([ids.shape[1] - len(response) for response in completions], device=runner.device)
    groups = []
    # Pad Gram matrices within each span group. A 32-token opening should never
    # enter a 768×768 eigensolve just because a full response is in the same replay.
    for kind in SPAN_KINDS.values():
        indices = np.flatnonzero(layout[:, 3] == kind)
        indices = indices[np.argsort(layout[indices, 2], kind="stable")]
        for first in range(0, len(indices), chunk_size):
            batch = indices[first : first + chunk_size]
            rows, starts, lengths, _ = torch.as_tensor(layout[batch], device=runner.device).long().unbind(dim=1)
            positions = torch.arange(max(3, int(layout[batch[-1], 2])), device=runner.device)
            columns = (first_token[rows, None] + starts[:, None] + positions).clamp_max(ids.shape[1] - 1)
            groups.append((batch, rows, columns, positions < lengths[:, None]))
    return ids, mask, groups


def _write_spans(output, indices, offsets, values):
    for index, packed in zip(indices, values.cpu().numpy(), strict=True):
        start, stop = offsets[index : index + 2]
        output[:, start:stop] = packed[:, : stop - start]


@torch.inference_mode()
def trace_response_windows(
    runner,
    prompts,
    completions,
    depth,
    layers,
    chunk_size,
    *,
    answer_starts=None,
    thinking_lengths=None,
    opening_width=32,
):
    """Use the destination response as fixed context for depth d-1 and depth d across full, prefix, and thinking spans."""
    layout = window_layout(
        completions,
        answer_starts=answer_starts,
        thinking_lengths=thinking_lengths,
        opening_width=opening_width,
    )
    offsets = np.r_[0, np.cumsum(layout[:, 2])]
    across_layers = layers if depth > 1 else 0
    shapes = {"states": layers, "within_depth": layers - 1, "across_depths": across_layers}
    arrays = {axis: np.empty((size, len(FIELDS), offsets[-1]), dtype=np.float32) for axis, size in shapes.items()}
    arrays["prior_modes"] = np.empty((across_layers, 3, offsets[-1]), dtype=np.float32)
    for axis in ("within_depth", "across_depths"):
        arrays[f"cka_{axis}"] = np.empty((shapes[axis], len(layout)), dtype=np.float32)
    if not len(layout):
        return {"layout": layout, "offsets": offsets, **arrays}

    ids, mask, groups = _prepare_replay_batch(runner, prompts, completions, layout, layers, chunk_size)
    prior_depth = [None] * layers
    prior_layer = None
    alignment = {
        axis: torch.empty(arrays[f"cka_{axis}"].shape, dtype=torch.float32, device=runner.device)
        for axis in ("within_depth", "across_depths")
    }

    def capture(layer, recurrence, hidden):
        nonlocal prior_layer
        current = []
        for group, (indices, rows, columns, valid) in enumerate(groups):
            selected = hidden[rows[:, None], columns]
            gram = centered_state_gram(selected, valid)
            current.append((selected, gram))
            if recurrence < depth:
                eigenvalues, directions = torch.linalg.eigh(gram)
                support = eigenvalues[..., -3:] > eigenvalues[..., -1:].clamp_min(0) * 1e-6
                modes = (directions[..., -3:] * support[..., None, :]).flip(-1).transpose(-1, -2)
                _write_spans(arrays["prior_modes"][layer], indices, offsets, modes)
                continue
            _write_spans(arrays["states"][layer], indices, offsets, decompose_token_gram(gram))
            if depth > 1:
                previous, previous_gram = prior_depth[layer][group]
                update = token_gram(selected, previous, valid)
                _write_spans(arrays["across_depths"][layer], indices, offsets, decompose_token_gram(update))
                alignment["across_depths"][layer, indices] = centered_gram_alignment(previous_gram, gram)
            if layer > 0:
                previous, previous_gram = prior_layer[group]
                update = token_gram(selected, previous, valid)
                _write_spans(arrays["within_depth"][layer - 1], indices, offsets, decompose_token_gram(update))
                alignment["within_depth"][layer - 1, indices] = centered_gram_alignment(previous_gram, gram)
        if recurrence < depth:
            prior_depth[layer] = current
        else:
            prior_depth[layer] = None
            prior_layer = current

    runner.set_depth(depth)
    depths = [1] if depth == 1 else [depth - 1, depth]
    with observe_prompt_layers(runner.core, depths, capture, verify_norm_boundary=True):
        _, states, _ = runner.core(
            input_ids=ids,
            use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, ids.shape[1])},
            position_ids=(mask.long().cumsum(dim=-1) - 1).clamp_min(0),
        )
    if len(states) != depth:
        raise RuntimeError("Ouro did not execute the requested response replay depth.")
    arrays.update({f"cka_{axis}": values.cpu().numpy() for axis, values in alignment.items()})
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise FloatingPointError("A generated-token spectrum contains nonfinite values.")
    return {"layout": layout, "offsets": offsets, **arrays}


@torch.inference_mode()
def trace_past_response_updates(
    runner,
    prompts,
    prior_completions,
    depth,
    layers,
    chunk_size,
    *,
    answer_starts=None,
    thinking_lengths=None,
    opening_width=32,
):
    """Leak-free past-only replay: pass depth-(d-1) completions Y_{d-1} through depths d-1 and d."""
    if depth < 2:
        raise ValueError("Past-only source-response replay requires depth >= 2.")
    layout = window_layout(
        prior_completions,
        answer_starts=answer_starts,
        thinking_lengths=thinking_lengths,
        opening_width=opening_width,
    )
    offsets = np.r_[0, np.cumsum(layout[:, 2])]
    arrays = {
        "past_across_depths": np.empty((layers, len(FIELDS), offsets[-1]), dtype=np.float32),
        "past_cka_across_depths": np.empty((layers, len(layout)), dtype=np.float32),
    }
    if not len(layout):
        return {"past_layout": layout, "past_offsets": offsets, **arrays}

    ids, mask, groups = _prepare_replay_batch(runner, prompts, prior_completions, layout, layers, chunk_size)
    prior_depth = [None] * layers
    cka = torch.empty((layers, len(layout)), dtype=torch.float32, device=runner.device)

    def capture(layer, recurrence, hidden):
        current = []
        for group, (indices, rows, columns, valid) in enumerate(groups):
            selected = hidden[rows[:, None], columns]
            gram = centered_state_gram(selected, valid)
            if recurrence < depth:
                current.append((selected, gram))
                continue
            previous, previous_gram = prior_depth[layer][group]
            update = token_gram(selected, previous, valid)
            _write_spans(arrays["past_across_depths"][layer], indices, offsets, decompose_token_gram(update))
            cka[layer, indices] = centered_gram_alignment(previous_gram, gram)
        if recurrence < depth:
            prior_depth[layer] = current
        else:
            prior_depth[layer] = None

    runner.set_depth(depth)
    with observe_prompt_layers(runner.core, [depth - 1, depth], capture, verify_norm_boundary=True):
        _, states, _ = runner.core(
            input_ids=ids,
            use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, ids.shape[1])},
            position_ids=(mask.long().cumsum(dim=-1) - 1).clamp_min(0),
        )
    if len(states) != depth:
        raise RuntimeError("Ouro did not execute the requested past-only replay depth.")
    arrays["past_cka_across_depths"] = cka.cpu().numpy()
    if not all(np.isfinite(values).all() for values in arrays.values()):
        raise FloatingPointError("A past-only generated-token spectrum contains nonfinite values.")
    return {"past_layout": layout, "past_offsets": offsets, **arrays}
