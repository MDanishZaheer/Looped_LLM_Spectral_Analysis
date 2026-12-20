"""Measure a near-cap recurrent KV cache before locking the generation batch size."""

import math
import time

import torch


def kv_bytes_per_case(core_config, depth, context):
    # K and V, two bytes each in BF16, for every physical layer and recurrence.
    return 4 * core_config.num_key_value_heads * core_config.head_dim * core_config.num_hidden_layers * depth * context


def memory_peak():
    free, total = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    external = max(0, total - free - reserved)
    physical_peak = max(total - free, external + torch.cuda.max_memory_reserved())
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "peak_device_fraction": physical_peak / total}


@torch.inference_mode()
def probe_cache(runner, depth, context, size, token_id):
    ids = torch.full((size, context - 1), token_id, device=runner.device, dtype=torch.long)
    mask = torch.ones_like(ids)
    runner.set_depth(depth)
    cache, state, count = runner._forward(ids, mask)
    next_token = runner.model.lm_head(state).argmax(dim=-1, keepdim=True)
    mask = torch.nn.functional.pad(mask, (0, 1), value=1)
    cache, _, actual = runner._forward(next_token, mask, cache)
    if count != depth or actual != depth or cache.get_seq_length() != context:
        raise RuntimeError("The VRAM probe did not allocate the full recurrent KV cache.")
    torch.cuda.synchronize()
    return memory_peak()


def calibrate_batch(runner, inputs, config):
    depth = config["depths"][-1]
    longest = max(inputs, key=len)
    context = len(longest) + config["max_new_tokens"]
    per_case = kv_bytes_per_case(runner.core.config, depth, context)
    target = config["target_peak_vram_fraction"]
    limit = config["maximum_peak_vram_fraction"]
    ceiling = config["checkpoint_group_size"]
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    # The first probe leaves room for model workspaces before the measured correction.
    estimate = (target * total - (total - free) - 1.25 * 2**30) / per_case
    size = min(ceiling, max(1, int(estimate)))
    tested = {}
    for _ in range(6):
        if size in tested:
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            measurement = probe_cache(runner, depth, context, size, longest[-1])
        except torch.OutOfMemoryError:
            measurement = None
        tested[size] = measurement
        if measurement is None:
            print(f"VRAM probe batch {size} exceeded available memory.", flush=True)
            size = max(1, size * 3 // 4)
            continue
        fraction = measurement["peak_device_fraction"]
        measurement["seconds"] = time.perf_counter() - started
        print(f"VRAM probe batch {size} · {fraction:.1%} device peak at {context} cached tokens", flush=True)
        if .90 <= fraction <= limit or size == ceiling and fraction <= limit:
            break
        correction = (target - fraction) * total / per_case
        step = math.floor(correction) if correction < 0 else max(1, math.floor(correction))
        size = min(ceiling, max(1, size + step))
    torch.cuda.empty_cache()
    eligible = [size for size, value in tested.items() if value and value["peak_device_fraction"] <= limit]
    if not eligible:
        raise RuntimeError("The full-cap GPU memory probe found no batch within the configured VRAM ceiling.")
    selected = max(eligible)
    return {"batch_size": selected, "depth": depth, "cached_tokens": context, "kv_bytes_per_case": per_case,
            "total_gib": total / 2**30, "selected": tested[selected],
            "probes": [{"batch_size": size, "measurement": value} for size, value in tested.items()]}
