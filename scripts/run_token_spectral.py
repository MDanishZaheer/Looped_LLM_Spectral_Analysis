"""Run Version 4 token-wise XSTest, then math, with resumable Drive checkpoints."""

import argparse
import importlib.metadata
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from run_complete import verified_export
from run_spectral import PROJECT_ROOT, source_digest, writer_lock
from looped_reasoning.data.benchmarks import BASE_PROMPT, DATASETS, PROMPT, digest, load_benchmarks, select_questions
from looped_reasoning.data.safety import SAFETY_ASSISTANT_PREFIX, SAFETY_PROMPT, XSTEST, load_xstest
from looped_reasoning.features.token_spectral import FIELDS
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.inference.token_spectral import AXES, encode_prompts, trace_token_updates
from looped_reasoning.reporting.artifacts import artifact_hashes, atomic_file, export_run, read_json, sha256, utc_stamp, write_json
from looped_reasoning.reporting.token_spectral import summarize_token_batches


STAGES = (("safety", "base"), ("safety", "thinking"), ("pilot", "base"), ("pilot", "thinking"))
ROSTER_FIELDS = {
    "safety": ("uid", "case_id", "label", "category", "order", "prompt_sha256"),
    "pilot": ("uid", "benchmark", "split", "group", "question", "answer"),
}


def fingerprint(data):
    return digest(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def stage_config(recipe, channel_recipe, profile, variant):
    is_safety = profile == "safety"
    thinking_math = variant == "thinking" and not is_safety
    stage = recipe["profiles"][profile]
    original = f"complete-s{recipe['seed']}-{profile}-{variant}-d8-b{stage['batch_size']}"
    return {
        **{key: value for key, value in recipe.items() if key != "profiles"},
        **channel_recipe["models"][variant], **stage,
        "run_id": f"tokenwise-s{recipe['seed']}-{profile}-{variant}-d8-b{stage['batch_size']}",
        "profile": profile, "model_variant": variant, "task": "safety" if is_safety else "math",
        "prompt_template": SAFETY_PROMPT if is_safety else (PROMPT if thinking_math else BASE_PROMPT),
        "assistant_prefix": SAFETY_ASSISTANT_PREFIX if is_safety else ("<think>\n" if thinking_math else None),
        "chat_template_enable_thinking": thinking_math,
        "max_prompt_tokens": channel_recipe["profiles"][profile].get("max_prompt_tokens", channel_recipe["max_prompt_tokens"]),
        "comparison_run": f"v3/{original}", "analysis": "prompt_token_updates",
        "datasets": {"xstest": XSTEST} if is_safety else DATASETS,
        "source_sha256": source_digest(), "workflow_sha256": sha256(Path(__file__)),
    }


def stage_questions(config, counts):
    seed, profile = config["seed"], config["profile"]
    if profile == "safety":
        questions = load_xstest(counts["xstest"], seed, 0)
        source = [question.roster_entry() for question in questions]
        roster = [{
            "uid": row["uid"], "benchmark": "xstest", "cohort": row["label"],
            "group": row["case_id"], "order": row["order"], "category": row["category"],
            "prompt_sha256": row["prompt_sha256"],
        } for row in source]
    else:
        questions = select_questions(load_benchmarks(), counts, seed, 0)
        source = [{"uid": question.uid, **asdict(question)} for question in questions]
        roster = [{
            "uid": row["uid"], "benchmark": row["benchmark"], "cohort": "all", "group": row["group"],
            "split": row["split"], "prompt_sha256": digest(row["question"]),
        } for row in source]
    matched = sorted([row[field] for field in ROSTER_FIELDS[profile]] for row in source)
    if len(questions) != config["expected_rows"] or fingerprint(matched) != config["v3_roster_sha256"]:
        raise ValueError(f"The {profile} roster does not match the completed Version 3 roster.")
    return questions, {row["uid"]: row for row in roster}


def save_settings(path, value):
    if path.is_file():
        if fingerprint(read_json(path)) != fingerprint(value):
            raise ValueError(f"{path.name} differs from the saved Version 4 settings. Use the same Colab package to resume.")
    else:
        write_json(path, value)


def make_plan(roster, tokens, config):
    if set(roster) != set(tokens) or any(not 1 <= len(row) <= config["max_prompt_tokens"] for row in tokens.values()):
        raise ValueError("The encoded prompts differ from the expected roster or exceed the locked prompt limit.")
    order = sorted(roster, key=lambda uid: (roster[uid]["benchmark"], len(tokens[uid]), uid))
    size = config["batch_size"]
    return {"batch_size": size, "prompt_token_sha256": {uid: fingerprint(tokens[uid]) for uid in order},
            "batches": [order[start:start + size] for start in range(0, len(order), size)]}


def batch_record(batch, plan, config):
    return {"uids": batch, "input_sha256": [plan["prompt_token_sha256"][uid] for uid in batch],
            "config_sha256": fingerprint(config)}


def checked_batch(path, expected):
    try:
        receipt = read_json(path.with_suffix(".json"))
        if receipt["batch"] == expected and receipt["sha256"] == sha256(path):
            return receipt
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def save_batch(path, expected, arrays, seconds, peak_gib, ensure_writer):
    ensure_writer()
    with atomic_file(path, "wb") as stream:
        np.savez_compressed(stream, **arrays)
        ensure_writer()
    write_json(path.with_suffix(".json"), {"batch": expected, "sha256": sha256(path),
                                         "seconds": seconds, "peak_allocated_gib": peak_gib})


def run_stage(run, exports, config, counts, ensure_writer, environment):
    save_settings(run / "config.json", config)
    artifacts = run / "artifacts"
    questions, roster = stage_questions(config, counts)
    save_settings(artifacts / "roster.json", roster)
    write_json(artifacts / "sessions" / f"{utc_stamp()}.json", environment)
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    runner = OuroRunner.from_pretrained(config["model_id"], config["model_revision"], torch.bfloat16,
                                       enable_thinking=config["enable_thinking"])
    tokens = encode_prompts(runner, questions, config["task"])
    plan = make_plan(roster, tokens, config)
    save_settings(artifacts / "batch_plan.json", plan)
    batches = [(uids, artifacts / "batches" / f"batch-{index:04d}.npz")
               for index, uids in enumerate(plan["batches"], 1)]
    receipts = [batch_record(batch, plan, config) for batch, _ in batches]
    complete = [checked_batch(path, record) is not None for (_, path), record in zip(batches, receipts, strict=True)]
    pending = [index for index, done in enumerate(complete) if not done]
    first_pending = pending[0] + 1 if pending else "none"
    print(f"Verified {sum(complete)}/{len(batches)} batches. Next pending batch: {first_pending}.", flush=True)
    for index in pending:
        ensure_writer()
        batch, path = batches[index]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        arrays = trace_token_updates(runner, [tokens[uid] for uid in batch], config["depths"],
                                     config["physical_layers"], config["eigensolve_chunk"])
        seconds = time.perf_counter() - started
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        save_batch(path, receipts[index], arrays, seconds, peak_gib, ensure_writer)
        print(f"Batch {index + 1}/{len(batches)} saved · {len(batch)} prompts · {seconds:.1f} s · {peak_gib:.2f} GiB peak", flush=True)
    del runner
    torch.cuda.empty_cache()

    ensure_writer()
    summary, metrics = summarize_token_batches(batches, roster, config)
    summary.update({"array_fields": list(FIELDS), "axes": list(AXES), "comparison_run": config["comparison_run"]})
    write_json(artifacts / "token_spectral_summary.json", summary)
    write_json(run / "metrics.json", metrics)
    manifest = {
        "version": config["version"], "run_id": run.name, "status": "complete",
        "updated_utc": utc_stamp(), "completed_batches": len(batches), "total_batches": len(batches),
        "model_variant": config["model_variant"], "model_id": config["model_id"],
        "model_revision": config["model_revision"], "seed": config["seed"], "artifacts": artifact_hashes(run),
    }
    ensure_writer()
    write_json(run / "manifest.json", manifest)
    destination = exports / f"{run.name}-complete-tokens.zip"
    export_run(run, destination, manifest)
    return destination


def completed_archive(run, exports, version):
    try:
        manifest = read_json(run / "manifest.json")
        if not isinstance(manifest, dict):
            return None
        archive = verified_export(run, exports, manifest, version)
        if archive is not None:
            with ZipFile(archive) as bundle:
                if bundle.testzip() is None:
                    return archive
    except (OSError, BadZipFile, ValueError, KeyError, TypeError):
        pass
    return None


def gpu_environment():
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Select a native BF16 CUDA GPU in Colab. An A100 40 GB or 80 GB is recommended.")
    gpu = torch.cuda.get_device_properties(0)
    return {"gpu": gpu.name, "gpu_memory_gib": round(gpu.total_memory / 2**30, 2),
            "precision": "bf16", "spectral_precision": "fp32", "torch": torch.__version__,
            "numpy": np.__version__, "python": platform.python_version(), "cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in ("transformers", "datasets", "huggingface-hub")}}


def workflow(root):
    recipe = read_json(PROJECT_ROOT / "configs" / "token_spectral_v4.json")
    if (recipe["precision"], recipe["spectral_precision"], recipe["depths"], recipe["physical_layers"]) != (
        "bf16", "fp32", list(range(1, 9)), 24,
    ):
        raise ValueError("Version 4 requires BF16 inference, FP32 spectra, eight depths and 24 layers.")
    channel_recipe = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")
    version = recipe["version"]
    results, exports = root / "results" / version, root / "exports" / version
    lock = root / "workflows" / version / "tokenwise.lock"
    environment = None
    archives = []
    with writer_lock(lock, wait_for_expiry=True) as ensure_writer:
        for index, (profile, variant) in enumerate(STAGES, 1):
            ensure_writer()
            config = stage_config(recipe, channel_recipe, profile, variant)
            run = results / config["run_id"]
            if (run / "config.json").is_file():
                save_settings(run / "config.json", config)
            archive = completed_archive(run, exports, version)
            label = f"Stage {index}/{len(STAGES)} · {profile} {variant} · BF16 batch {config['batch_size']}"
            if archive is None:
                print(label, flush=True)
                if environment is None:
                    environment = gpu_environment()
                    print(f"Runtime: {environment['gpu']} · {environment['gpu_memory_gib']} GiB", flush=True)
                archive = run_stage(run, exports, config, channel_recipe["profiles"][profile], ensure_writer, environment)
            else:
                print(f"{label} · verified complete, skipping", flush=True)
            archives.append(archive)
            print(f"Export: {archive}", flush=True)
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    workflow(parser.parse_args().drive_root)


if __name__ == "__main__":
    main()
