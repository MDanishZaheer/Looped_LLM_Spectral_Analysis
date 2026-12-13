"""GPU activity sampling and bounded batch-size calibration."""

import shutil
import subprocess
import threading
import time
from collections import defaultdict
from dataclasses import replace
from math import ceil
from statistics import mean

import torch

from .layer_readout import math_layer_readout, math_reference_tokens
from .safety import trace_safety, safety_prompt


GIB = 2**30
ACTIVITY_TARGET = 90.0
BATCH_SIZES = (2, 4, 8, 16, 32)


class BatchCalibrationError(RuntimeError):
    """Raised when calibration finds no batch with enough VRAM headroom."""


class GpuActivity:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        executable = shutil.which("nvidia-smi")
        if executable:
            self.thread = threading.Thread(target=self._poll, args=(executable,), daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=3)

    def _poll(self, executable):
        # Colab and the local test setup each expose a single physical GPU.
        command = [executable, "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
        while not self.stop.is_set():
            try:
                output = subprocess.run(command, capture_output=True, text=True, timeout=2, check=True)
                fields = output.stdout.strip().splitlines()
                if len(fields) != 1:
                    return
                activity, memory = (int(item.strip()) for item in fields[0].split(","))
                self.samples.append((time.monotonic(), activity, memory))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(self.interval)

    def readings(self, start):
        return [
            {"seconds": round(stamp - start, 3), "gpu_busy_pct": activity, "device_used_mib": memory}
            for stamp, activity, memory in list(self.samples) if stamp >= start
        ]

    def summary(self, start):
        rows = [(activity, memory) for stamp, activity, memory in self.samples if stamp >= start]
        if not rows:
            return {"samples": 0, "mean_gpu_busy_pct": None, "fraction_at_target": None, "device_peak_used_mib": None}
        return {
            "samples": len(rows),
            "mean_gpu_busy_pct": round(mean(activity for activity, _ in rows), 1),
            "fraction_at_target": sum(activity >= ACTIVITY_TARGET for activity, _ in rows) / len(rows),
            "device_peak_used_mib": max(memory for _, memory in rows),
        }


def prompt_lengths(runner, questions, safety):
    prompts = [
        safety_prompt(runner, question) if safety else runner.math_prompt(question)
        for question in questions
    ]
    encoded = runner.tokenizer(prompts, add_special_tokens=False, return_length=True)
    return dict(zip((question.uid for question in questions), encoded["length"], strict=True))


def summarize_prompt_budget(questions, lengths, config, model_context_tokens):
    max_new_tokens = config.get("max_new_tokens", 0)
    prompt_limit = min(config["max_prompt_tokens"], model_context_tokens - max_new_tokens)
    by_benchmark = defaultdict(list)
    for question in questions:
        by_benchmark[question.benchmark].append(lengths[question.uid])
    benchmarks = {}
    for benchmark, counts in sorted(by_benchmark.items()):
        counts.sort()
        benchmarks[benchmark] = {
            "inputs": len(counts),
            "p95_prompt_tokens": counts[ceil(0.95 * (len(counts) - 1))],
            "max_prompt_tokens": counts[-1],
            "over_limit": sum(count > prompt_limit for count in counts),
        }
    return {
        "profile": config["profile"],
        "model_context_tokens": model_context_tokens,
        "prompt_limit_tokens": prompt_limit,
        "max_new_tokens": max_new_tokens,
        "benchmarks": benchmarks,
        "over_limit": {name: row["over_limit"] for name, row in benchmarks.items() if row["over_limit"]},
    }


def proposed_batch_sizes(free_bytes, total_bytes, bytes_per_sequence, count, safety):
    reserve = max(int(0.75 * GIB), int(0.15 * total_bytes))
    available = max(0, free_bytes - reserve)
    cap = count if safety else min(count, available // bytes_per_sequence)
    return [size for size in BATCH_SIZES if size <= cap], reserve


def choose_batch_size(candidates):
    safe = [candidate for candidate in candidates if candidate["batch_size"] in BATCH_SIZES and candidate["status"] == "ok"]
    if not safe:
        raise BatchCalibrationError("None of batch sizes 2, 4, 8, 16 or 32 fit the calibration. Select a GPU with more free memory.")
    fastest = max(safe, key=lambda row: row["examples_per_second"])
    near_peak = [
        row for row in safe
        if row["examples_per_second"] >= 0.95 * fastest["examples_per_second"]
        and row["activity"]["samples"] >= 3
        and row["activity"]["mean_gpu_busy_pct"] >= ACTIVITY_TARGET
    ]
    return max(near_peak, key=lambda row: row["examples_per_second"]) if near_peak else fastest


def probe_batch(runner, sample, config, probe_tokens, readout_sample=None):
    depths = config["depths"]
    if config["task"] == "safety":
        trace_safety(runner, sample, depths, config["max_prompt_tokens"])
        return 0
    trace = runner.trace(sample, depths[-1:], config["max_prompt_tokens"], probe_tokens)
    if config.get("layer_readout"):
        context = min(config["max_prompt_tokens"] + config["max_new_tokens"],
                      runner.core.config.max_position_embeddings)
        math_layer_readout(runner, readout_sample if readout_sample is not None else sample, depths, context)
    return sum(row[0]["generated_tokens"] for row in trace.observations)


def autotune_batch(runner, questions, lengths, config):
    safety = config["task"] == "safety"
    longest = max(lengths.values())
    model = runner.core.config
    probe_tokens = 0 if safety else min(24, config["max_new_tokens"])
    cuda = torch.cuda
    cuda.empty_cache()
    free_bytes, total_bytes = cuda.mem_get_info(runner.device)
    bytes_per_token = 2 * model.num_key_value_heads * model.head_dim * 2 * config["physical_layers"] * max(config["depths"])
    # The cap covers the full configured output length, not only the short timing probe.
    kv_per_sequence = 0 if safety else bytes_per_token * (longest + config["max_new_tokens"])
    grid, reserve = proposed_batch_sizes(free_bytes, total_bytes, kv_per_sequence, len(questions), safety)
    if not grid:
        raise BatchCalibrationError("No candidate batch size fits the estimated memory and roster limits.")
    representatives = sorted(questions, key=lambda question: (-lengths[question.uid], question.uid))[:4]
    if any(question.gradient for question in questions):
        representatives[0] = replace(representatives[0], gradient=True)
    longest_context = longest_answer = None
    reference_workload = None
    if not safety and config.get("layer_readout"):
        prefixes, targets = math_reference_tokens(runner, questions)
        context_lengths = [len(prefix) + len(target) - 1 for prefix, target in zip(prefixes, targets, strict=True)]
        answer_lengths = [len(target) for target in targets]
        longest_context = questions[max(range(len(questions)), key=context_lengths.__getitem__)]
        longest_answer = questions[max(range(len(questions)), key=answer_lengths.__getitem__)]
        reference_workload = {"max_context_tokens": max(context_lengths), "max_answer_tokens": max(answer_lengths)}
    warmup_references = [longest_context] if longest_context is not None else None
    probe_batch(runner, representatives[:1], config, probe_tokens, warmup_references)
    cuda.synchronize(runner.device)
    results = []
    with GpuActivity() as sampler:
        for size in grid:
            sample = [representatives[index % len(representatives)] for index in range(size)]
            cuda.empty_cache()
            cuda.reset_peak_memory_stats(runner.device)
            started = time.monotonic()
            repeats = 0
            generated = 0
            try:
                readout_sample = None if longest_context is None else [longest_context] + [longest_answer] * (size - 1)
                for _ in range(4):
                    # Include both padded context and answer-token projection pressure in the probe.
                    generated += probe_batch(runner, sample, config, probe_tokens, readout_sample)
                    cuda.synchronize(runner.device)
                    repeats += 1
                    if repeats >= 2 and time.monotonic() - started >= 1.6:
                        break
                seconds = time.monotonic() - started
                peak_bytes = cuda.max_memory_allocated(runner.device)
                free_now, _ = cuda.mem_get_info(runner.device)
                reclaimable = cuda.memory_reserved(runner.device) - cuda.memory_allocated(runner.device)
                remaining = free_now + reclaimable
                # Reserve the entire decode budget because the short probe may emit EOS early.
                future_kv = 0 if safety else size * bytes_per_token * config["max_new_tokens"]
                projected_peak = peak_bytes + future_kv
                # Compare the projected allocation and the capacity left by other processes.
                available_capacity = remaining + cuda.memory_allocated(runner.device)
                status = "ok" if projected_peak + reserve <= available_capacity else "insufficient_headroom"
                result = {
                    "batch_size": size, "status": status, "seconds": seconds, "repeats": repeats,
                    "examples_per_second": size * repeats / seconds,
                    "generated_tokens_per_second": None if safety else generated / seconds,
                    "peak_allocated_gib": round(peak_bytes / GIB, 3),
                    "projected_peak_gib": round(projected_peak / GIB, 3),
                    "activity": sampler.summary(started),
                }
            except torch.cuda.OutOfMemoryError:
                result = {"batch_size": size, "status": "out_of_memory"}
            results.append(result)
            print(f"Batch calibration · {size} inputs · {result['status']}", flush=True)
    cuda.empty_cache()
    selected = choose_batch_size(results)
    return {
        "batch_size": selected["batch_size"], "target_gpu_busy_pct": ACTIVITY_TARGET,
        "longest_prompt_tokens": longest, "probe_new_tokens": probe_tokens,
        "reference_readout_workload": reference_workload,
        "reserved_headroom_gib": round(reserve / GIB, 3), "candidates": results,
    }
