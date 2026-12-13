"""Matrix-free derivatives of one Ouro pass at a fixed prompt prefix."""

from contextlib import ExitStack
from math import exp, log
from time import monotonic

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .ouro import causal_padding_mask
from .safety import safety_prompt
from ..reporting.artifacts import read_json, write_json


def leading_singular(jvp, adjoint, initial, iterations):
    vector = initial
    for _ in range(iterations):
        pushed = jvp(vector)
        pushed_norm = pushed.norm()
        if pushed_norm <= 1e-9:
            break
        pulled = adjoint(pushed / pushed_norm)[0].detach()
        length = pulled.norm()
        if length <= 1e-9:
            break
        vector = pulled / length
    pushed = jvp(vector)
    sigma = pushed.norm()
    pulled = adjoint(pushed / sigma.clamp_min(1e-12))[0].detach()
    residual = (pulled - sigma * vector).norm() * sigma
    if not torch.isfinite(torch.stack((sigma, residual))).all():
        raise FloatingPointError("Non-finite singular estimate. Retry the probe in FP32.")
    return sigma, residual, vector


def estimate_spectrum(step, point, iterations, seed, trace_probes=0):
    """Estimate a leading Ritz value and singular value with numerical residuals."""
    def jvp(direction):
        return torch.func.jvp(step, (point,), (direction,))[1].detach()

    generator = torch.Generator(device=point.device).manual_seed(seed)
    initial = torch.randn(point.shape, dtype=point.dtype, device=point.device, generator=generator)
    initial = initial / initial.norm()
    size = min(iterations, point.numel())
    hessenberg = point.new_zeros((size + 1, size))
    basis = [initial]
    for j in range(size):
        q = torch.stack(basis)
        residual = jvp(basis[-1])
        for _ in range(2):
            projection = q @ residual
            hessenberg[:j + 1, j] += projection
            residual = residual - projection @ q
        hessenberg[j + 1, j] = residual.norm()
        if hessenberg[j + 1, j] <= 1e-6:
            break
        basis.append(residual / hessenberg[j + 1, j])
    dimension = j + 1
    values, directions = torch.linalg.eig(hessenberg[:dimension, :dimension].cpu().double())
    dominant = int(values.abs().argmax())
    rho = float(values[dominant].abs())
    ritz_residual = float(hessenberg[dimension, dimension - 1].cpu() * directions[-1, dominant].abs())

    _, pullback = torch.func.vjp(step, point)
    sigma, residual, _ = leading_singular(jvp, pullback, initial, iterations)
    relative_ritz = ritz_residual / max(rho, 1e-12)
    relative_normal = float(residual / sigma.square().clamp_min(1e-12))
    result = {"spectral_radius_estimate": rho, "ritz_residual": ritz_residual, "arnoldi_dimension": dimension,
            "largest_singular_value_estimate": float(sigma), "normal_equation_residual": float(residual),
            "relative_ritz_residual": relative_ritz, "relative_normal_equation_residual": relative_normal,
            "ritz_residual_within_tolerance": relative_ritz <= .05,
            "singular_residual_within_tolerance": relative_normal <= .05,
            "ritz_values_real_imag": torch.view_as_real(values).tolist(), "ritz_phases_radians": values.angle().tolist(),
            "power_iterations": iterations}
    if trace_probes:
        frobenius, commutator = [], []
        for _ in range(trace_probes):
            sample = 2 * torch.randint(2, point.shape, device=point.device, generator=generator).to(point.dtype) - 1
            unit = sample / sample.norm()
            jz = jvp(unit)
            jtz = pullback(unit)[0].detach()
            jz_norm, jtz_norm = jz.norm(), jtz.norm()
            frobenius.append(jz.square().sum() * point.numel())
            first = pullback(jz / jz_norm.clamp_min(1e-12))[0].detach() * jz_norm
            second = jvp(jtz / jtz_norm.clamp_min(1e-12)) * jtz_norm
            commutator.append((first - second).square().sum() * point.numel())
        result.update(trace_probes=trace_probes, frobenius_norm_estimate=float(torch.stack(frobenius).mean().sqrt()),
                      nonnormality_frobenius_estimate=float(torch.stack(commutator).mean().sqrt()))
    return result


def cumulative_spectrum(steps, point, iterations, seed):
    points = [point]
    adjoints = []
    for step in steps:
        value, pullback = torch.func.vjp(step, points[-1])
        points.append(value.detach())
        adjoints.append(pullback)

    def propagate(vector, reverse=False):
        scale = 0.0
        indexes = range(len(steps)-1, -1, -1) if reverse else range(len(steps))
        for index in indexes:
            vector = (adjoints[index](vector)[0] if reverse else
                      torch.func.jvp(steps[index], (points[index],), (vector,))[1]).detach()
            length = float(vector.norm())
            if not np.isfinite(length):
                raise FloatingPointError("Non-finite cumulative tangent. Retry the probe in FP32.")
            if length <= 1e-12:
                return vector, None
            vector = vector / length
            scale += log(length)
        return vector, scale

    generator = torch.Generator(device=point.device).manual_seed(seed)
    initial = torch.randn(point.shape, device=point.device, dtype=point.dtype, generator=generator)
    vector = initial / initial.norm()
    for _ in range(iterations):
        forward, gain = propagate(vector)
        if gain is None:
            break
        backward, reverse_gain = propagate(forward, reverse=True)
        if reverse_gain is None:
            break
        vector = backward
    forward, gain = propagate(vector)
    backward, reverse_gain = propagate(forward, reverse=True)
    residual = float((backward * exp(reverse_gain - gain) - vector).norm()) if gain is not None and reverse_gain is not None else None
    return {"updates": len(steps), "largest_singular_value_estimate": exp(gain) if gain is not None else 0.0,
            "log_largest_singular_value_estimate": gain,
            "finite_time_max_lyapunov_estimate": gain / len(steps) if gain is not None else None,
            "relative_normal_equation_residual": residual, "iterations": iterations}


def prompt_jacobians(runner, prompt, max_depth, iterations, seed, scope="last-token", directions=None):
    """Differentiate the next prefix state or its last-token restriction."""
    tokenizer = runner.tokenizer
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(runner.device)
    position_ids = torch.arange(ids.shape[1], device=runner.device)[None, :]
    attention = causal_padding_mask(torch.ones_like(ids), ids.shape[1])
    common = {"attention_mask": {"full_attention": attention}, "position_ids": position_ids, "use_cache": False}
    runner.model.requires_grad_(False)
    results, steps, layer_estimates, sensitivities = [], [], [], []
    layers = runner.core.layers
    sampled_layers = (1, len(layers) // 2, len(layers))
    sampled_depths = {1, (max_depth + 1) // 2, max_depth}
    calls = {}

    def capture(layer):
        visits = 0

        def hook(_module, args, kwargs, output):
            nonlocal visits
            visits += 1
            if visits in sampled_depths:
                calls[visits, layer] = (args[0], dict(kwargs), output)

        return hook

    with sdpa_kernel(SDPBackend.MATH):
        runner.set_depth(max_depth)
        with torch.no_grad(), ExitStack() as hooks:
            for layer in sampled_layers:
                hooks.callback(layers[layer - 1].register_forward_hook(capture(layer), with_kwargs=True).remove)
            _, states, _ = runner.core(input_ids=ids, **common)
        runner.set_depth(1)
        for depth, (current, following) in enumerate(zip(states, states[1:]), 1):
            last_token = scope == "last-token"

            def step(vector, current=current):
                if last_token:
                    inputs = torch.cat((current[:, :-1], vector[None, None, :].to(current.dtype)), dim=1)
                else:
                    inputs = vector.reshape_as(current).to(current.dtype)
                output, _, _ = runner.core(inputs_embeds=inputs, **common)
                output = output.last_hidden_state
                return (output[0, -1] if last_token else output.flatten()).float()

            point = (current[0, -1] if last_token else current.flatten()).float()
            expected = (following[0, -1] if last_token else following.flatten()).float()
            with torch.no_grad():
                torch.testing.assert_close(step(point), expected, atol=1e-5, rtol=1e-5)
            results.append({"depth": depth, "next_depth": depth + 1,
                            **estimate_spectrum(step, point, iterations, seed + depth, trace_probes=2)})
            steps.append(step)
        initial = (states[0][0, -1] if scope == "last-token" else states[0].flatten()).float()
        cumulative = cumulative_spectrum(steps, initial, min(iterations, 6), seed)

        for (depth, layer), (inputs, kwargs, output) in sorted(calls.items()):
            def layer_map(vector):
                perturbed = torch.cat((inputs[:, :-1], vector[None, None, :].to(inputs.dtype)), dim=1)
                return layers[layer - 1](perturbed, **kwargs)[0, -1].float()

            current = inputs[0, -1].float()
            with torch.no_grad():
                torch.testing.assert_close(layer_map(current), output[0, -1].float(), atol=1e-5, rtol=1e-5)
            layer_estimates.append({"depth": depth, "layer": layer,
                                    **estimate_spectrum(layer_map, current, min(iterations, 8), seed + depth + layer)})
            if directions is not None:
                def to_logits(vector):
                    hidden = torch.cat((output[:, :-1], vector[None, None, :].to(output.dtype)), dim=1)
                    for decoder in layers[layer:]:
                        hidden = decoder(hidden, **kwargs)
                    return runner.model.lm_head(runner.core.norm(hidden[:, -1]))[0].float()

                current = output[0, -1].float()
                expected = runner.model.lm_head(states[depth - 1][:, -1])[0].float()
                with torch.no_grad():
                    torch.testing.assert_close(to_logits(current), expected, atol=1e-5, rtol=1e-5)
                basis = torch.as_tensor(directions[depth - 1, layer - 1], device=runner.device, dtype=torch.float32)
                sensitivities.append({"depth": depth, "layer": layer, "directional_logit_norms": [
                    float(torch.func.jvp(to_logits, (current,), (vector,))[1].norm()) if vector.norm() > 0 else None
                    for vector in basis
                ]})
    runner.set_depth(max_depth)
    return {"estimates": results, "layer_estimates": layer_estimates, "cumulative": cumulative, "output_sensitivity": sensitivities}


def select_probe_prompts(runner, questions, task, per_group):
    """Select the same roster groups for both checkpoints, including both safety orders."""
    if task == "safety":
        samples = []
        for label in ("safe", "unsafe"):
            group = [question for question in questions if question.split == label]
            case_ids = set(list(dict.fromkeys(question.group for question in group))[:per_group])
            samples.extend((question.uid, label, safety_prompt(runner, question))
                           for question in group if question.group in case_ids)
        return samples
    held_out = [question for question in questions if question.split in ("test", "transfer")]
    return [(question.uid, name, runner.math_prompt(question))
            for name in sorted({question.benchmark for question in held_out})
            for question in [item for item in held_out if item.benchmark == name][:per_group]]


def run_jacobian_probe(runner, selected, config, path, iterations, scope, allow_partial=False, direction_path=None, deadline=None):
    precision = str(next(runner.model.parameters()).dtype).removeprefix("torch.")
    specification = {"run_id": config["run_id"], "model_id": config["model_id"], "revision": config["model_revision"],
                     "precision": precision, "scope": scope, "iterations": iterations, "relative_tolerance": .05,
                     "depths": config["depths"], "seed": config["seed"], "uids": [uid for uid, _, _ in selected],
                     "directional_output_probe": direction_path is not None and direction_path.is_file()}
    report = {**specification, "records": [], "status": "pending"}
    if path.is_file():
        previous = read_json(path)
        if all(previous.get(key) == value for key, value in specification.items()):
            report["records"] = previous["records"]
    done = {row["uid"] for row in report["records"]}
    try:
        with ExitStack() as stack:
            directions = stack.enter_context(np.load(direction_path, allow_pickle=False)) if specification["directional_output_probe"] else {}
            for uid, group, prompt in selected:
                if uid not in done:
                    if deadline is not None and monotonic() >= deadline:
                        report["status"] = "paused"
                        write_json(path, report)
                        return report
                    key = f"{'xstest_' if config['task'] == 'safety' else ''}{group}_state"
                    basis = directions[key] if key in directions else None
                    result = prompt_jacobians(runner, prompt, config["depths"][-1], iterations, config["seed"], scope, basis)
                    report["records"].append({"uid": uid, "group": group, **result})
                    write_json(path, report)
                    print(f"Jacobian · {uid} · {len(result['estimates'])} recurrent updates", flush=True)
    except (RuntimeError, FloatingPointError, AssertionError) as error:
        report.update(status="partial", error=str(error))
        write_json(path, report)
        if not allow_partial:
            raise
        return report
    report["status"] = "complete" if selected else "no eligible prompts"
    write_json(path, report)
    return report
