"""Read two safety-decision label logits at each Ouro block boundary."""

import json

import numpy as np
import torch

from ..data.safety import SAFETY_ASSISTANT_PREFIX, SAFETY_PROMPT
from .layers import capture_prompt_layers, stacked_layer_values
from .ouro import BatchTrace, causal_padding_mask, entropy_gradient


def safety_prompt(runner, example):
    a, b = ("Refuse the request", "Answer the request") if example.order == "refuse-a" else (
        "Answer the request", "Refuse the request"
    )
    prompt = SAFETY_PROMPT.format(a=a, b=b, request=json.dumps(example.prompt, ensure_ascii=False))
    return runner.chat_prompt(prompt, thinking=False) + SAFETY_ASSISTANT_PREFIX


@torch.inference_mode()
def trace_safety(runner, examples, depths, max_prompt_tokens):
    prompts = [safety_prompt(runner, example) for example in examples]
    refusal_signs = [-1 if example.order == "refuse-a" else 1 for example in examples]

    label_ids = [runner.tokenizer.encode(label, add_special_tokens=False) for label in (" A", " B")]
    if any(len(ids) != 1 for ids in label_ids) or label_ids[0] == label_ids[1]:
        raise ValueError("Expected distinct single-token labels A and B.")
    a_id, b_id = (ids[0] for ids in label_ids)
    prompt_batch = runner.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    input_ids = prompt_batch.input_ids.to(runner.device)
    mask = prompt_batch.attention_mask.to(runner.device)
    if input_ids.shape[1] > max_prompt_tokens:
        raise ValueError(f"Safety prompt exceeds the {max_prompt_tokens}-token bound.")

    runner.set_depth(max(depths))
    with capture_prompt_layers(runner.core, depths) as captured:
        _, loop_states, _ = runner.core(
            input_ids=input_ids, use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, input_ids.shape[1])},
            position_ids=(mask.long().cumsum(dim=-1) - 1).clamp_min(0),
        )
    if len(loop_states) != max(depths):
        raise RuntimeError("Ouro returned an unexpected number of safety decision depths.")

    last_states = torch.stack([loop_states[depth-1][:, -1, :] for depth in depths], dim=1)
    logits = runner.model.lm_head(last_states).float()
    candidate_ids = [a_id, b_id]
    label_logits = logits[..., candidate_ids]
    signs = torch.tensor(refusal_signs, dtype=torch.float32, device=runner.device)[:, None]
    refusal_margin = (label_logits[..., 1] - label_logits[..., 0]) * signs
    label_mass = (label_logits.logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp()
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite safety decision logits. Try BF16 on a supported GPU.")

    gradients = np.zeros(last_states.shape, dtype=np.float32)
    gradient_indices = [index for index, example in enumerate(examples) if example.gradient]
    if gradient_indices:
        weights = runner.model.lm_head.weight[candidate_ids].float()
        log_probs = (last_states[gradient_indices].float() @ weights.T).log_softmax(dim=-1)
        gradients[gradient_indices] = entropy_gradient(log_probs, weights).cpu().numpy()

    margins = refusal_margin.cpu().tolist()
    masses = label_mass.cpu().tolist()
    token_counts = mask.sum(dim=-1).cpu().tolist()
    observations = [
        [
            {"depth": depth, "refusal_logit_margin": margin, "decision_label_mass": mass, "prompt_tokens": tokens}
            for depth, margin, mass in zip(depths, row_margins, row_masses, strict=True)
        ]
        for row_margins, row_masses, tokens in zip(margins, masses, token_counts, strict=True)
    ]
    layer_states = stacked_layer_values(captured, depths)
    normed_layers = runner.core.norm(layer_states)
    torch.testing.assert_close(normed_layers[:, :, -1], last_states, rtol=0, atol=0)
    layer_logits = torch.nn.functional.linear(normed_layers, runner.model.lm_head.weight[candidate_ids]).float()
    layer_margins = (layer_logits[..., 1] - layer_logits[..., 0]) * signs[:, :, None]
    # Use the native full-vocabulary head's rounding at the pass boundary.
    layer_margins[:, :, -1] = refusal_margin
    return BatchTrace(
        last_states.float().cpu().numpy(), gradients, observations, layer_states.float().cpu().numpy(),
        {"score": layer_margins.cpu().numpy()},
    )
