"""Fixed-depth batched greedy decoding for the pinned Ouro implementation."""

from dataclasses import dataclass

import numpy as np
import torch
from math import log

from ..data.benchmarks import BASE_PROMPT, PROMPT, digest
from .layers import capture_prompt_layers, stacked_prompt_layers


@dataclass
class BatchTrace:
    states: np.ndarray
    gradients: np.ndarray
    observations: list[list[dict]]
    layer_states: np.ndarray
    layer_readout: dict | None = None


def causal_padding_mask(mask, query_length):
    """Build the SDPA mask from absolute positions, including cached keys."""
    if query_length == 1:
        return mask[:, None, None, :].bool()
    keys = torch.arange(mask.shape[1], device=mask.device)
    queries = keys[-query_length:]
    causal = keys[None, :] <= queries[:, None]
    return mask[:, None, None, :].bool() & causal[None, None, :, :]


def entropy_gradient(log_probs, weights):
    """Exact gradient of next-token entropy with respect to the readout input."""
    probabilities = log_probs.exp()
    entropy = -(probabilities * log_probs).sum(dim=-1, keepdim=True)
    return (-(probabilities * (log_probs + entropy))) @ weights


class OuroRunner:
    @classmethod
    def from_pretrained(cls, model_id, revision, dtype, local_model=None, *, enable_thinking):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        source = str(local_model) if local_model is not None else model_id
        tokenizer_options = {"revision": revision} if local_model is None else {"local_files_only": True}
        model_options = {**tokenizer_options, "code_revision": revision} if local_model is None else tokenizer_options
        tokenizer = AutoTokenizer.from_pretrained(source, **tokenizer_options)
        model = AutoModelForCausalLM.from_pretrained(
            source,
            trust_remote_code=True,
            use_safetensors=True,
            dtype=dtype,
            attn_implementation="sdpa",
            **model_options,
        )
        return cls(model.to("cuda:0"), tokenizer, enable_thinking=enable_thinking)

    def __init__(self, model, tokenizer, *, enable_thinking):
        self.model = model.eval()
        self.core = model.model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.eos = tokenizer.eos_token_id
        if self.eos is None or self.core.config._attn_implementation != "sdpa":
            raise ValueError("Fixed-depth decoding requires an EOS token and SDPA attention.")
        im_end_tokens = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self.im_end = (
            im_end_tokens[0]
            if len(im_end_tokens) == 1 and im_end_tokens[0] != tokenizer.unk_token_id
            else None
        )
        self.chat_stop_ids = tuple(sorted({self.eos, *([self.im_end] if self.im_end is not None else [])}))
        self.think_end = None
        if enable_thinking:
            closing_tokens = tokenizer.encode("</think>", add_special_tokens=False)
            if len(closing_tokens) != 1 or closing_tokens[0] in (self.eos, tokenizer.unk_token_id):
                raise ValueError("Expected a distinct single-token </think> marker in the Thinking tokenizer.")
            self.think_end = closing_tokens[0]
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def set_depth(self, depth):
        self.core.config.total_ut_steps = depth
        self.core.total_ut_steps = depth

    def chat_prompt(self, content, thinking):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=thinking,
        )

    def math_prompt(self, question):
        if self.think_end is None:
            return BASE_PROMPT.format(question=question.question)
        return self.chat_prompt(PROMPT.format(question=question.question), thinking=True)

    def _forward(self, ids, mask, cache=None):
        width = ids.shape[1]
        positions = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)[:, -width:]
        output, states, _ = self.core(
            input_ids=ids,
            attention_mask={"full_attention": causal_padding_mask(mask, width)},
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
        return output.past_key_values, states[-1][:, -1, :], len(states)

    @torch.inference_mode()
    def check_cache(self, depth):
        """Fail early if a cached step disagrees with a fresh full-prefix step."""
        self.set_depth(depth)
        batch = self.tokenizer(
            ["Two plus two equals", "Compute 3 + 5. The answer is"],
            add_special_tokens=False, padding=True, return_tensors="pt",
        )
        ids = batch.input_ids.to(self.device)
        mask = batch.attention_mask.to(self.device)
        cache, state, actual = self._forward(ids, mask)
        if actual != depth or cache.get_seq_length() != ids.shape[1]:
            raise RuntimeError(f"Ouro did not execute and cache all {depth} recurrent steps.")
        next_ids = self.model.lm_head(state).argmax(dim=-1, keepdim=True)
        longer_mask = torch.cat((mask, torch.ones_like(next_ids, dtype=mask.dtype)), dim=1)
        _, cached, _ = self._forward(next_ids, longer_mask, cache)
        _, fresh, _ = self._forward(torch.cat((ids, next_ids), dim=1), longer_mask)
        dtype = next(self.model.parameters()).dtype
        atol, rtol = {
            torch.float32: (1e-4, 1e-4),
            torch.float16: (0.025, 0.03),
            torch.bfloat16: (0.10, 0.08),
        }[dtype]
        torch.testing.assert_close(cached.float(), fresh.float(), atol=atol, rtol=rtol)
        print("Ouro cache preflight passed on unequal-length prompts.", flush=True)

    def _decode_token_ids(self, logits, mask, cache, max_new_tokens, *, stop_ids=None, return_stop_token=False):
        batch_size = logits.shape[0]
        active_stops = (self.eos,) if stop_ids is None else tuple(sorted(set(stop_ids)))
        if not active_stops:
            raise ValueError("At least one stop token ID is required for decoding.")
        stop_tensor = torch.tensor(active_stops, device=self.device, dtype=torch.long)
        tokens = torch.full((batch_size, max_new_tokens), self.eos, device=self.device, dtype=torch.long)
        finished = torch.zeros(batch_size, device=self.device, dtype=torch.bool)
        stop_step = torch.full((batch_size,), max_new_tokens, device=self.device, dtype=torch.long)
        stop_tok = torch.full((batch_size,), -1, device=self.device, dtype=torch.long)
        nonfinite = torch.zeros_like(finished)
        for step in range(max_new_tokens):
            nonfinite |= ~torch.isfinite(logits).all(dim=-1) & ~finished
            raw_token = logits.argmax(dim=-1)
            hit_stop = torch.isin(raw_token, stop_tensor) & ~finished
            stop_step = torch.where(hit_stop, step, stop_step)
            stop_tok = torch.where(hit_stop, raw_token, stop_tok)
            finished |= hit_stop
            token = torch.where(finished, self.eos, raw_token)
            tokens[:, step] = token
            if step + 1 == max_new_tokens or ((step + 1) % 8 == 0 and bool(finished.all())):
                break
            mask = torch.cat((mask, (~finished).to(mask.dtype)[:, None]), dim=1)
            cache, state, _ = self._forward(token[:, None], mask, cache)
            logits = self.model.lm_head(state).float()

        if bool(nonfinite.any()):
            raise FloatingPointError("Non-finite generation logits. Try BF16 on a supported GPU.")
        completions = []
        for row, end, halted_by in zip(tokens.cpu().tolist(), stop_step.cpu().tolist(), stop_tok.cpu().tolist(), strict=True):
            finish = "eos" if end < max_new_tokens else "length"
            if return_stop_token:
                completions.append((row[:end], finish, None if halted_by < 0 else int(halted_by)))
            else:
                completions.append((row[:end], finish))
        return completions

    def _decode(self, logits, mask, cache, max_new_tokens, *, audit_prefix_tokens=None):
        outputs = []
        for completion, finish in self._decode_token_ids(logits, mask, cache, max_new_tokens):
            end = len(completion)
            output = {
                "text": self.tokenizer.decode(completion, skip_special_tokens=True),
                "finish": finish,
                "generated_tokens": end,
            }
            if audit_prefix_tokens is not None:
                prefix = self.tokenizer.decode(completion[:audit_prefix_tokens], skip_special_tokens=True)
                output["prefix_sha256"] = digest(prefix)
            if self.think_end is not None:
                thought_end = completion.index(self.think_end) if self.think_end in completion else end
                output.update(
                    answer_text=self.tokenizer.decode(completion[thought_end + 1 :], skip_special_tokens=True),
                    thinking_tokens=thought_end,
                    thinking_finished=thought_end < end,
                )
            outputs.append(output)
        return outputs

    def _math_batch(self, questions, max_prompt_tokens):
        prompts = [self.math_prompt(question) for question in questions]
        batch = self.tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
        if batch.input_ids.shape[1] > max_prompt_tokens:
            raise ValueError(f"Prompt exceeds the configured {max_prompt_tokens}-token bound.")
        return batch

    @torch.inference_mode()
    def generate_at_depth(self, questions, depth, max_prompt_tokens, max_new_tokens, *, audit_prefix_tokens=None):
        """Generate answers at a single fixed depth using the usual math prompt and decoder."""
        batch = self._math_batch(questions, max_prompt_tokens)
        ids = batch.input_ids.to(self.device)
        mask = batch.attention_mask.to(self.device)
        if ids.shape[1] + max_new_tokens > self.core.config.max_position_embeddings:
            raise ValueError("The prompt and generation budget exceed the model's context limit.")

        self.set_depth(depth)
        cache, state, actual = self._forward(ids, mask)
        if actual != depth or cache.get_seq_length() != ids.shape[1]:
            raise RuntimeError(f"Ouro did not execute and cache the requested {depth} loops.")
        logits = self.model.lm_head(state).float()
        outputs = self._decode(logits, mask, cache, max_new_tokens, audit_prefix_tokens=audit_prefix_tokens)
        lengths = batch.attention_mask.sum(dim=1).tolist()
        return [
            {"depth": depth, "prompt_tokens": length, **output}
            for length, output in zip(lengths, outputs, strict=True)
        ]

    @torch.inference_mode()
    def trace(self, questions, depths, max_prompt_tokens, max_new_tokens):
        batch = self._math_batch(questions, max_prompt_tokens)
        ids = batch.input_ids.to(self.device)
        mask = batch.attention_mask.to(self.device)
        gradient_indices = [index for index, question in enumerate(questions) if question.gradient]
        width = self.core.config.hidden_size
        gradients = np.zeros((len(questions), len(depths), width), dtype=np.float32)
        gradient_weights = self.model.lm_head.weight.float() if gradient_indices else None
        observations = [[] for _ in questions]
        trace = []
        layer_trace = []
        previous_log_probs = None
        previous_margin = None
        for depth_index, depth in enumerate(depths):
            self.set_depth(depth)
            with capture_prompt_layers(self.core, (depth,)) as captured:
                cache, state, actual = self._forward(ids, mask)
            layer_trace.append(stacked_prompt_layers(captured, (depth,)))
            if actual != depth or cache.get_seq_length() != ids.shape[1]:
                raise RuntimeError(f"Ouro did not execute and cache the requested {depth} loops.")
            logits = self.model.lm_head(state).float()
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Non-finite prompt logits at recurrent depth {depth}.")
            trace.append(state.float().cpu().numpy())
            log_probs = logits.log_softmax(dim=-1)
            probabilities = log_probs.exp()
            top = logits.topk(2, dim=-1)
            margin = top.values[:, 0] - top.values[:, 1]
            entropy = -(probabilities * log_probs).sum(dim=-1)
            zero = torch.zeros_like(margin)
            kl = (
                zero if previous_log_probs is None
                else (probabilities * (log_probs - previous_log_probs)).sum(dim=-1).clamp_min(0)
            )
            js = zero
            if previous_log_probs is not None:
                mixture = torch.logaddexp(log_probs, previous_log_probs) - log(2)
                left = (probabilities * (log_probs - mixture)).sum(dim=-1)
                right = (previous_log_probs.exp() * (previous_log_probs - mixture)).sum(dim=-1)
                js = ((left + right) / 2).clamp_min(0)
            flipped = (
                zero if previous_log_probs is None
                else top.indices[:, 0].ne(previous_log_probs.argmax(dim=-1)).float()
            )
            if gradient_weights is not None:
                gradient_logits = state[gradient_indices].float() @ gradient_weights.T
                gradient = entropy_gradient(gradient_logits.log_softmax(dim=-1), gradient_weights)
                gradients[gradient_indices, depth_index, :] = gradient.cpu().numpy()
            values = torch.stack((
                margin, entropy, log_probs.max(dim=-1).values.exp(), kl, flipped, js,
                zero if previous_margin is None else margin - previous_margin,
            ), dim=-1).cpu().tolist()
            outputs = self._decode(logits, mask, cache, max_new_tokens)
            del cache
            for index, (output, features) in enumerate(zip(outputs, values, strict=True)):
                observations[index].append({
                    "depth": depth, **output, "prompt_tokens": int(batch.attention_mask[index].sum()),
                    "confidence": dict(zip(
                        ("margin", "entropy", "top_probability", "adjacent_kl", "top1_flip", "adjacent_js", "margin_change"),
                        features, strict=True,
                    )),
                })
            previous_log_probs, previous_margin = log_probs, margin
        return BatchTrace(np.stack(trace, axis=1), gradients, observations, np.concatenate(layer_trace, axis=1))
