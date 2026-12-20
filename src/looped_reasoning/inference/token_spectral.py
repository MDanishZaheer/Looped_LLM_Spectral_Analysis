"""Collect all prompt-token update spectra in a single eight-pass prefill."""

from functools import partial

import numpy as np
import torch

from ..features.token_spectral import FIELDS, centered_gram_alignment, centered_state_gram, decompose_token_gram, token_gram
from .layers import observe_prompt_layers
from .ouro import causal_padding_mask
from .safety import safety_prompt


UPDATE_AXES = ("across_depths", "within_depth")
AXES = (*UPDATE_AXES, "states")


def update_grid(axis, depth_count, layers):
    return {"across_depths": (depth_count - 1, layers), "within_depth": (depth_count, layers - 1),
            "states": (depth_count, layers)}[axis]


def encode_prompts(runner, questions, task):
    format_prompt = partial(safety_prompt, runner) if task == "safety" else runner.math_prompt
    inputs = runner.tokenizer([format_prompt(question) for question in questions], add_special_tokens=False)
    return {question.uid: tokens for question, tokens in zip(questions, inputs["input_ids"], strict=True)}


@torch.inference_mode()
def trace_token_updates(runner, inputs, depths, layers, chunk_size):
    """Keep one pass of activations in memory and flush Gram decompositions in chunks."""
    if not inputs or any(not tokens for tokens in inputs) or depths != list(range(1, len(depths) + 1)):
        raise ValueError("Token analysis requires nonempty prompts and consecutive depths starting at one.")
    if runner.core.config.num_hidden_layers != layers or runner.tokenizer.padding_side != "left":
        raise ValueError("The model layers or padding side differ from the locked protocol.")
    if max(map(len, inputs)) > runner.core.config.max_position_embeddings:
        raise ValueError("A prompt exceeds the checkpoint's context limit.")

    encoded = runner.tokenizer.pad({"input_ids": inputs}, padding=True, return_attention_mask=True, return_tensors="pt")
    ids = encoded.input_ids.to(runner.device)
    mask = encoded.attention_mask.to(runner.device).bool()
    width = ids.shape[1]
    offsets = np.r_[0, np.cumsum([len(tokens) for tokens in inputs])]
    results = {
        axis: np.empty((*update_grid(axis, len(depths), layers), len(FIELDS), offsets[-1]), dtype=np.float32)
        for axis in AXES
    }
    prior_pass = [None] * layers
    prior_state_grams = [None] * layers
    prior_layer = None
    prior_layer_gram = None
    alignments = {axis: torch.empty((*update_grid(axis, len(depths), layers), len(inputs)), device=runner.device)
                  for axis in UPDATE_AXES}
    pending = []

    def flush():
        if not pending:
            return
        # Flatten coordinates and prompts so the eigensolver's working set is bounded.
        grams = torch.cat([gram for _, _, _, gram in pending])
        packed = torch.cat([decompose_token_gram(chunk) for chunk in grams.split(chunk_size)]).cpu().numpy()
        for (axis, depth_index, layer_index, _), block in zip(pending, np.split(packed, len(pending)), strict=True):
            output = results[axis][depth_index, layer_index]
            for start, stop, row in zip(offsets[:-1], offsets[1:], block, strict=True):
                length = stop - start
                output[[0, 3], start:stop] = row[[0, 3], :length]
                output[1:3, start:stop] = row[1:3, width-length:]
                output[4:, start:stop] = row[4:, width-length:]
        pending.clear()

    def capture(layer, depth, hidden):
        nonlocal prior_layer, prior_layer_gram
        state_gram = centered_state_gram(hidden, mask)
        pending.append(("states", depth - 1, layer, state_gram))
        if depth > 1:
            pending.append(("across_depths", depth - 2, layer, token_gram(hidden, prior_pass[layer], mask)))
            alignments["across_depths"][depth - 2, layer] = centered_gram_alignment(prior_state_grams[layer], state_gram)
        if layer > 0:
            pending.append(("within_depth", depth - 1, layer - 1, token_gram(hidden, prior_layer, mask)))
            alignments["within_depth"][depth - 1, layer - 1] = centered_gram_alignment(prior_layer_gram, state_gram)
        if len(pending) * len(inputs) >= chunk_size:
            flush()
        prior_layer = hidden.detach()
        prior_pass[layer] = prior_layer
        prior_layer_gram = state_gram
        prior_state_grams[layer] = state_gram

    runner.set_depth(depths[-1])
    with observe_prompt_layers(runner.core, depths, capture, verify_norm_boundary=True):
        _, pass_states, _ = runner.core(
            input_ids=ids, use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, width)},
            position_ids=(mask.long().cumsum(dim=-1) - 1).clamp_min(0),
        )
    if len(pass_states) != len(depths):
        raise RuntimeError("The token prefill did not execute all requested recurrent passes.")
    flush()
    if not all(np.isfinite(values).all() for values in results.values()):
        raise FloatingPointError("A token spectrum contains nonfinite values.")
    return {"offsets": offsets, "token_ids": np.asarray([token for row in inputs for token in row]), **results,
            **{f"cka_{axis}": value.cpu().numpy() for axis, value in alignments.items()}}
