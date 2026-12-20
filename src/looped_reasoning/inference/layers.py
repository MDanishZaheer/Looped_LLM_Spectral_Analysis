"""Inspect hidden states at individual Ouro layer and recurrence boundaries."""

from contextlib import contextmanager

import torch


@contextmanager
def observe_prompt_layers(core, depths, observe, *, verify_norm_boundary=False):
    layers = core.layers[:core.config.num_hidden_layers]
    selected = set(depths)
    visits = [0] * len(layers)
    last_layer_output = None
    norm_visits = 0

    def save_layer(index):
        def save(_module, _inputs, output):
            nonlocal last_layer_output
            visits[index] += 1
            if verify_norm_boundary and index == len(layers) - 1:
                last_layer_output = output
            if visits[index] in selected:
                observe(index, visits[index], output)
        return save

    def check_norm_boundary(_module, inputs):
        nonlocal last_layer_output, norm_visits
        norm_visits += 1
        # Ouro passes the final decoder-layer tensor directly into RMSNorm.
        if visits[-1] != norm_visits or not inputs or inputs[0] is not last_layer_output:
            raise RuntimeError("Ouro's recurrence normalization did not receive the captured final-layer tensor.")
        last_layer_output = None

    hooks = []
    try:
        for index, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(save_layer(index)))
        if verify_norm_boundary:
            hooks.append(core.norm.register_forward_pre_hook(check_norm_boundary))
        yield
    finally:
        for hook in hooks:
            hook.remove()
    if not layers or any(count != max(depths) for count in visits):
        raise RuntimeError("Expected one visit to every physical layer per requested Ouro recurrence.")
    if verify_norm_boundary and norm_visits != max(depths):
        raise RuntimeError("Expected one final normalization per requested Ouro recurrence.")


@contextmanager
def capture_prompt_layers(core, depths, observe=None):
    captured = [[] for _ in range(core.config.num_hidden_layers)]

    def capture(layer, _depth, output):
        value = output[:, -1, :] if observe is None else observe(output)
        captured[layer].append(value.detach().clone())

    with observe_prompt_layers(core, depths, capture):
        yield captured


def stacked_layer_values(captured, depths):
    if any(len(layer) != len(depths) for layer in captured):
        raise RuntimeError("The prompt layer traces are missing a requested recurrence.")
    return torch.stack([torch.stack(layer, dim=1) for layer in captured], dim=2)


def stacked_prompt_layers(captured, depths):
    # Batch, recurrence, physical layer, hidden channel. One host transfer per prefill.
    return stacked_layer_values(captured, depths).float().cpu().numpy()
