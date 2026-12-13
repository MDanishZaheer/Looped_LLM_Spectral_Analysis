"""Capture the last prompt token at each physical decoder layer."""

from contextlib import contextmanager

import torch


@contextmanager
def capture_prompt_layers(core, depths, observe=None):
    layers = core.layers[:core.config.num_hidden_layers]
    selected = set(depths)
    visits = [0] * len(layers)
    captured = [[] for _ in layers]

    def save_layer(index):
        def save(_module, _inputs, output):
            visits[index] += 1
            if visits[index] in selected:
                value = output[:, -1, :] if observe is None else observe(output)
                captured[index].append(value.detach().clone())
        return save

    hooks = []
    try:
        for index, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(save_layer(index)))
        yield captured
    finally:
        for hook in hooks:
            hook.remove()
    if not captured or any(count != max(depths) for count in visits):
        raise RuntimeError("Expected one visit to every physical layer per requested Ouro recurrence.")


def stacked_layer_values(captured, depths):
    if any(len(layer) != len(depths) for layer in captured):
        raise RuntimeError("The prompt layer traces are missing a requested recurrence.")
    return torch.stack([torch.stack(layer, dim=1) for layer in captured], dim=2)


def stacked_prompt_layers(captured, depths):
    # Batch, recurrence, physical layer, hidden channel. One host transfer per prefill.
    return stacked_layer_values(captured, depths).float().cpu().numpy()
