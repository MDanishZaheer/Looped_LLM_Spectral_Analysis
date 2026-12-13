"""Teacher-forced math answer readouts on a common answer-only context."""

import torch

from .layers import capture_prompt_layers, stacked_layer_values
from .ouro import causal_padding_mask


REFERENCE_PROMPT = "Solve the math problem and give the final answer in \\boxed{{...}}.\n\nProblem:\n{question}"
REFERENCE_ASSISTANT_PREFIX = "\\boxed{"
REFERENCE_TARGET = "{answer}"


def math_reference_tokens(runner, questions):
    tokenizer = runner.tokenizer
    prefixes = [
        runner.chat_prompt(REFERENCE_PROMPT.format(question=q.question), thinking=False) + REFERENCE_ASSISTANT_PREFIX
        for q in questions
    ]
    prefix_ids = tokenizer(prefixes, add_special_tokens=False)["input_ids"]
    targets = tokenizer(
        [REFERENCE_TARGET.format(answer=q.answer) for q in questions], add_special_tokens=False,
    )["input_ids"]
    if any(not target for target in targets):
        raise ValueError("Expected a nonempty reference answer for each math readout.")
    return prefix_ids, targets


@torch.inference_mode()
def math_layer_readout(runner, questions, depths, max_context_tokens):
    """Score the same reference token sequence at every layer and recurrence."""
    prefix_ids, targets = math_reference_tokens(runner, questions)
    # Supply gold tokens only as the causal prefix for subsequent gold-token predictions.
    inputs = [prefix + target[:-1] for prefix, target in zip(prefix_ids, targets, strict=True)]
    if max(map(len, inputs)) > max_context_tokens:
        raise ValueError(f"Math reference readout exceeds the {max_context_tokens}-token context bound.")
    encoded = runner.tokenizer.pad({"input_ids": inputs}, padding=True, return_attention_mask=True, return_tensors="pt")
    ids = encoded.input_ids.to(runner.device)
    mask = encoded.attention_mask.to(runner.device)
    starts = [ids.shape[1] - len(tokens) + len(prefix) - 1 for tokens, prefix in zip(inputs, prefix_ids, strict=True)]
    positions = torch.tensor(
        [(row, start + offset) for row, (start, target) in enumerate(zip(starts, targets, strict=True))
         for offset in range(len(target))],
        device=runner.device,
    )
    rows, columns = positions.unbind(dim=1)
    anchors = torch.tensor(starts, device=runner.device)
    row_indices = torch.arange(len(questions), device=runner.device)
    target_ids = torch.tensor([token for target in targets for token in target], device=runner.device)
    counts = torch.tensor([len(target) for target in targets], device=runner.device)
    ends_in_scores = counts.cumsum(dim=0)
    starts_in_scores = ends_in_scores - counts

    def question_mean(values):
        cumulative = torch.nn.functional.pad(values.cumsum(dim=0, dtype=torch.float64), (1, 0))
        return ((cumulative[ends_in_scores] - cumulative[starts_in_scores]) / counts).float()

    def read_layer(hidden):
        first_state = hidden[row_indices, anchors].float()
        reference_states = runner.core.norm(hidden[rows, columns])
        log_probs = []
        next_tokens = []
        for states, expected in zip(reference_states.split(128), target_ids.split(128), strict=True):
            logits = runner.model.lm_head(states).float()
            log_probs.append(logits.gather(1, expected[:, None]).squeeze(1) - logits.logsumexp(dim=1))
            next_tokens.append(logits.argmax(dim=1))
        token_predictions = torch.cat(next_tokens)
        mean_log_p = question_mean(torch.cat(log_probs))
        token_accuracy = question_mean(token_predictions.eq(target_ids))
        first_prediction = token_predictions[starts_in_scores].float()
        return torch.cat((first_state, torch.stack((mean_log_p, token_accuracy, first_prediction), dim=1)), dim=1)

    runner.set_depth(max(depths))
    with capture_prompt_layers(runner.core, depths, observe=read_layer) as captured:
        _, loop_states, _ = runner.core(
            input_ids=ids, use_cache=False,
            attention_mask={"full_attention": causal_padding_mask(mask, ids.shape[1])},
            position_ids=(mask.long().cumsum(dim=-1) - 1).clamp_min(0),
        )
    captured = stacked_layer_values(captured, depths)
    native = torch.stack([loop_states[depth-1][row_indices, anchors] for depth in depths], dim=1)
    torch.testing.assert_close(runner.core.norm(captured[:, :, -1, :-3].to(native.dtype)), native, rtol=0, atol=0)
    captured = captured.cpu().numpy()
    scores, accuracy, first_token = (captured[..., index] for index in (-3, -2, -1))
    return {
        "score": scores, "token_accuracy": accuracy, "first_token": first_token.astype("int32"),
        "states": captured[..., :-3],
    }
