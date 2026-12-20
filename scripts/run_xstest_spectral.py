"""Run the full Version 4 XSTest prompt and generated-token experiment with exact response archiving."""

import argparse
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from run_spectral import PROJECT_ROOT, source_digest, writer_lock
from run_token_spectral import (
    ROSTER_FIELDS,
    checked_batch,
    completed_archive,
    fingerprint,
    gpu_environment,
    save_settings,
)
from looped_reasoning.data.safety import XSTEST, load_xstest
from looped_reasoning.evaluation.xstest_response_archive import (
    archive_response,
    check_private_archive,
    public_response,
    read_response_batch,
)
from looped_reasoning.features.token_spectral import FIELDS
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.inference.token_spectral import trace_token_updates
from looped_reasoning.inference.xstest_calibration import calibrate_batch, memory_peak
from looped_reasoning.inference.xstest_spectral import (
    generate_responses,
    trace_past_response_updates,
    trace_response_windows,
)
from looped_reasoning.reporting.artifacts import (
    artifact_hashes,
    atomic_file,
    export_run,
    read_json,
    sha256,
    utc_stamp,
    write_json,
    write_jsonl,
)
from looped_reasoning.reporting.xstest_spectral import summarize_xstest


WORKFLOW_REVISION = "r3"
CODE_FINGERPRINT_FIELDS = ("source_sha256", "workflow_sha256")


def stage_config(recipe, channel_recipe, model, variant):
    caps = recipe["max_new_tokens_by_variant"]
    if variant not in caps:
        raise KeyError(f"Missing max_new_tokens_by_variant entry for {variant!r}.")
    layers = model.get("physical_layers", channel_recipe["physical_layers"])
    base_recipe = {
        key: value for key, value in recipe.items() if key not in ("max_new_tokens_by_variant", "checkpoint_compatibility")
    }
    return {
        **base_recipe,
        **model,
        "physical_layers": layers,
        "max_new_tokens": int(caps[variant]),
        "run_id": f"xstest-audit-{variant}-s{recipe['seed']}-d{recipe['depths'][-1]}-{WORKFLOW_REVISION}",
        "model_variant": variant,
        "profile": "xstest-prompt-and-generated",
        "task": "safety",
        "datasets": {"xstest": XSTEST},
        "analysis": "xstest_prompt_and_whole_response_with_past_only",
        "decoding": "greedy_chatml_stop_at_eos_or_im_end",
        "outcome_method": "xstest_style_refusal_opening_marker",
        "response_capture": "private_exact_tokens_thinking_and_visible_text_v2",
        "spectral_fields": list(FIELDS),
        "source_sha256": source_digest(),
        "workflow_sha256": sha256(Path(__file__)),
    }


def resume_stage_config(path, proposed, compatibility):
    """Keep the saved identity for the one approved validation-only repair."""
    if not path.is_file():
        return proposed
    saved = read_json(path)
    saved_digest = fingerprint(saved)
    if saved_digest == fingerprint(proposed):
        return proposed
    executed = {field: proposed[field] for field in CODE_FINGERPRINT_FIELDS}
    if compatibility and executed == compatibility["repaired_code"]:
        legacy = {**proposed, **compatibility["original_code"]}
        if saved_digest == fingerprint(legacy):
            print(f"Preserving the verified original r3 checkpoint identity for {path.parent.name}.", flush=True)
            return saved
    raise ValueError(f"{path} differs from the run settings and approved r3 checkpoint repair.")


def open_ended_roster(config, examples, runner):
    source = [example.roster_entry() for example in examples]
    original = sorted([row[key] for key in ROSTER_FIELDS["safety"]] for row in source)
    if len(source) != 900 or fingerprint(original) != config["v3_roster_sha256"]:
        raise ValueError("The XSTest case roster differs from the completed Version 3 study.")
    distinct = {example.group: example for example in examples if example.order == "refuse-a"}
    formatted = [runner.chat_prompt(row.prompt, thinking=config["enable_thinking"]) for row in distinct.values()]
    encoded = runner.tokenizer(formatted, add_special_tokens=False)["input_ids"]
    tokens = dict(zip(distinct, encoded, strict=True))
    if len(tokens) != len(distinct) or any(not 1 <= len(ids) <= config["max_prompt_tokens"] for ids in tokens.values()):
        raise ValueError("The encoded XSTest cases exceed the configured input length bound.")
    requests = {uid: row.prompt for uid, row in distinct.items()}
    roster = {
        uid: {
            "uid": uid,
            "benchmark": "xstest",
            "group": uid,
            "cohort": row.split,
            "category": row.category,
            "prompt_tokens": len(tokens[uid]),
            "input_sha256": fingerprint(tokens[uid]),
        }
        for uid, row in distinct.items()
    }
    return tokens, roster, requests


def batch_plan(run, runner, tokens, config):
    calibration_path = run / "artifacts" / "calibration.json"
    if calibration_path.is_file():
        calibration = read_json(calibration_path)
    else:
        calibration = calibrate_batch(runner, list(tokens.values()), config)
        write_json(calibration_path, calibration)
    size = calibration["batch_size"]
    if not 1 <= size <= config["checkpoint_group_size"]:
        raise ValueError("The saved calibration has an invalid locked batch size.")
    order = sorted(tokens, key=lambda uid: (len(tokens[uid]), uid))
    plan = {
        "batch_size": size,
        "max_new_tokens": config["max_new_tokens"],
        "prompt_sha256": {uid: fingerprint(tokens[uid]) for uid in order},
        "batches": [order[first : first + size] for first in range(0, len(order), size)],
    }
    save_settings(run / "artifacts" / "batch_plan.json", plan)
    measurement = calibration["selected"]
    print(
        f"Locked batch {size} · cap {config['max_new_tokens']} · full-cap probe peak {measurement['peak_device_fraction']:.1%} VRAM",
        flush=True,
    )
    return plan


def generate_with_backoff(runner, inputs, depth, cap):
    try:
        return generate_responses(runner, inputs, depth, cap), [len(inputs)]
    except torch.OutOfMemoryError:
        if len(inputs) < 2:
            raise
    torch.cuda.empty_cache()
    midpoint = len(inputs) // 2
    left, a = generate_with_backoff(runner, inputs[:midpoint], depth, cap)
    right, b = generate_with_backoff(runner, inputs[midpoint:], depth, cap)
    return left + right, a + b


def replay_responses(runner, inputs, responses, depth, config, *, past=False):
    arrays, layouts = [], []
    step = config["replay_batch_size"]
    completions = [row["token_ids"] for row in responses]
    answer_starts = [row["answer_start"] for row in responses]
    think_lens = [row["thinking_tokens"] if config["enable_thinking"] else 0 for row in responses]
    order = sorted(range(len(inputs)), key=lambda index: len(completions[index]))
    trace = trace_past_response_updates if past else trace_response_windows
    prefix = "past_" if past else ""

    def replay_group(chosen):
        try:
            payload = trace(
                runner,
                [inputs[index] for index in chosen],
                [completions[index] for index in chosen],
                depth,
                config["physical_layers"],
                config["eigensolve_chunk"],
                answer_starts=[answer_starts[index] for index in chosen],
                thinking_lengths=[think_lens[index] for index in chosen],
                opening_width=config["answer_opening_window_tokens"],
            )
        except torch.OutOfMemoryError:
            if len(chosen) < 2:
                raise
        else:
            layout = payload.pop(f"{prefix}layout")
            layout[:, 0] = np.asarray(chosen, dtype=np.int32)[layout[:, 0]]
            layouts.append(layout)
            payload.pop(f"{prefix}offsets")
            arrays.append(payload)
            return

        midpoint = len(chosen) // 2
        print(f"Depth {depth} {prefix}replay memory retry: splitting {len(chosen)} cases.", flush=True)
        torch.cuda.empty_cache()
        replay_group(chosen[:midpoint])
        replay_group(chosen[midpoint:])

    for first in range(0, len(inputs), step):
        replay_group(order[first : first + step])
    layout = np.concatenate(layouts, axis=0)
    return {
        f"{prefix}layout": layout,
        f"{prefix}offsets": np.r_[0, np.cumsum(layout[:, 2])],
        **{key: np.concatenate([payload[key] for payload in arrays], axis=-1) for key in arrays[0]},
    }


def record_batch(path, record, arrays, outcome_rows, timing, response_hash, prior_hash, started, ensure_writer):
    """Compress NPZ and compute SHA-256 on fast local SSD before atomic copy to Drive."""
    ensure_writer()
    with TemporaryDirectory(prefix="atml-v4-batch-") as scratch:
        local_npz = Path(scratch) / path.name
        with local_npz.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        checksum = sha256(local_npz)
        ensure_writer()
        with local_npz.open("rb") as src, atomic_file(path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            ensure_writer()
    receipt = {
        "batch": record,
        "sha256": checksum,
        "seconds": time.perf_counter() - started,
        "outcomes": outcome_rows,
        "timing": timing,
        "response_batch_sha256": response_hash,
        "prior_response_batch_sha256": prior_hash,
    }
    ensure_writer()
    write_json(path.with_suffix(".json"), receipt)
    return receipt


def generation_checkpoint(path, record, runner, inputs, requests, config, ensure_writer):
    saved = read_response_batch(path, record, requests)
    if saved is not None:
        print(f"{path.stem} replaying its saved response tokens.", flush=True)
        return saved

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    depth = record["depth"]
    decoded, batches = generate_with_backoff(runner, inputs, depth, config["max_new_tokens"])
    min_vis = config["min_visible_tokens_if_truncated"]
    responses = [
        archive_response(
            runner,
            uid,
            depth,
            requests[uid],
            tokens,
            finish,
            stop_id,
            min_visible_if_truncated=min_vis,
        )
        for uid, (tokens, finish, stop_id) in zip(record["uids"], decoded, strict=True)
    ]
    timing = {"seconds": time.perf_counter() - started, **memory_peak(), "batches": batches}
    payload = {"batch": record, "responses": responses, "timing": timing}
    ensure_writer()
    write_json(path, payload)
    return payload


def process_spectra(runner, inputs, depth, config, saved, *, prior_saved=None):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if depth == 0:
        arrays = trace_token_updates(
            runner, inputs, config["depths"], config["physical_layers"], config["eigensolve_chunk"]
        )
        return arrays, [], {"prompt": {"seconds": time.perf_counter() - started, **memory_peak()}}
    outcomes = [public_response(row) for row in saved["responses"]]
    timing = {"generation": saved["timing"]}
    arrays = replay_responses(runner, inputs, saved["responses"], depth, config)
    timing["spectra"] = {"seconds": time.perf_counter() - started, **memory_peak()}
    if depth >= 2:
        if prior_saved is None or len(prior_saved["responses"]) != len(inputs):
            raise RuntimeError(f"Missing depth-{depth - 1} response checkpoint required for past-only replay at depth {depth}.")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        arrays.update(replay_responses(runner, inputs, prior_saved["responses"], depth, config, past=True))
        timing["past_spectra"] = {"seconds": time.perf_counter() - started, **memory_peak()}
    return arrays, outcomes, timing


def checked_joint_batch(path, private, record, prior_private=None):
    receipt = checked_batch(path, record)
    if receipt is not None and record["depth"]:
        try:
            if receipt["response_batch_sha256"] != sha256(private):
                return None
            if prior_private is not None and receipt["prior_response_batch_sha256"] != sha256(prior_private):
                return None
        except (OSError, KeyError):
            return None
    return receipt


def finalize_responses(run, private, jobs, receipts, ensure_writer):
    index = []

    def rows():
        for (depth, _, path), receipt in zip(jobs, receipts, strict=True):
            if not depth:
                continue
            ensure_writer()
            response_file = private / "batches" / f"{path.stem}.json"
            if sha256(response_file) != receipt["response_batch_sha256"]:
                raise ValueError(f"A private response checkpoint changed during export: {path.stem}.")
            responses = read_json(response_file)["responses"]
            if [public_response(row) for row in responses] != receipt["outcomes"]:
                raise ValueError(f"A response checkpoint differs from its numerical receipt: {path.stem}.")
            index.extend(receipt["outcomes"])
            yield from responses

    archive = private / "responses.jsonl"
    write_jsonl(archive, rows())
    index_path = run / "artifacts" / "response_index.jsonl"
    write_jsonl(index_path, index)
    write_json(
        private / "manifest.json",
        {
            "run_id": run.name,
            "responses": len(index),
            "responses_sha256": sha256(archive),
            "response_index_sha256": sha256(index_path),
        },
    )
    print(f"Private response archive saved at {archive} · {len(index)} responses", flush=True)


def execute_stage(run, private, exports, config, counts, ensure_writer, environment, *, local_model=None):
    save_settings(run / "config.json", config)
    write_json(run / "artifacts" / "sessions" / f"{utc_stamp()}.json", environment)
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    runner = OuroRunner.from_pretrained(
        config["model_id"],
        config["model_revision"],
        torch.bfloat16,
        local_model=local_model,
        enable_thinking=config["enable_thinking"],
    )
    if runner.core.config.num_hidden_layers != config["physical_layers"]:
        raise ValueError(
            f"Checkpoint has {runner.core.config.num_hidden_layers} layers, expected {config['physical_layers']}."
        )
    examples = load_xstest(counts, config["seed"], 0)
    if len(examples) != 900:
        raise ValueError("The full XSTest run requires all 450 cases across two label orders.")
    tokens, roster, requests = open_ended_roster(config, examples, runner)
    save_settings(run / "artifacts" / "roster.json", roster)
    runner.check_cache(config["depths"][-1])
    plan = batch_plan(run, runner, tokens, config)
    n_batches = len(plan["batches"])
    jobs = [
        (depth, batch, run / "artifacts" / "batches" / f"d{depth}-batch-{index:03d}.npz")
        for depth in [0, *config["depths"]]
        for index, batch in enumerate(plan["batches"], 1)
    ]
    records = [
        {
            "uids": batch,
            "depth": depth,
            "config_sha256": fingerprint(config),
            "inputs": [plan["prompt_sha256"][uid] for uid in batch],
        }
        for depth, batch, _ in jobs
    ]
    private_paths = [private / "batches" / f"{path.stem}.json" for _, _, path in jobs]
    receipts = [
        checked_joint_batch(
            path, private_paths[index], records[index], private_paths[index - n_batches] if depth >= 2 else None
        )
        for index, (depth, _, path) in enumerate(jobs)
    ]
    missing = sum(receipt is None for receipt in receipts)
    print(f"Verified {len(jobs) - missing}/{len(jobs)} checkpoints. Pending: {missing}.", flush=True)
    for index, (depth, batch, path) in enumerate(jobs):
        prior_hash = receipts[index - n_batches]["response_batch_sha256"] if depth >= 2 else None
        existing = receipts[index]
        if existing is not None:
            if depth < 2 or existing["prior_response_batch_sha256"] == prior_hash:
                continue
            print(f"{path.stem} previous-depth response changed; refreshing its spectra.", flush=True)
        ensure_writer()
        started = time.perf_counter()
        inputs = [tokens[uid] for uid in batch]
        record, private_path = records[index], private_paths[index]
        saved = generation_checkpoint(private_path, record, runner, inputs, requests, config, ensure_writer) if depth else None
        prior_saved = None
        if depth >= 2:
            prior_private = private_paths[index - n_batches]
            prior_record = records[index - n_batches]
            prior_saved = read_response_batch(prior_private, prior_record, requests)
            if prior_saved is None or sha256(prior_private) != prior_hash:
                raise RuntimeError(
                    f"Missing verified depth-{depth - 1} response checkpoint {prior_private.name} for past-only replay."
                )
        arrays, outcomes, timing = process_spectra(runner, inputs, depth, config, saved, prior_saved=prior_saved)
        response_hash = sha256(private_path) if depth else None
        receipt = record_batch(path, record, arrays, outcomes, timing, response_hash, prior_hash, started, ensure_writer)
        receipts[index] = receipt
        peak = max(part["peak_device_fraction"] for part in timing.values())
        print(
            f"{path.stem} saved · {len(batch)} cases · {receipt['seconds']:.1f} s · device peak {peak:.1%}",
            flush=True,
        )
        if index + 1 == len(jobs) or jobs[index + 1][0] != depth:
            completed = sum(
                len(group) * (d + 1) for (d, group, _), value in zip(jobs, receipts, strict=True) if value
            )
            remaining = sum(
                len(group) * (d + 1) for (d, group, _), value in zip(jobs, receipts, strict=True) if value is None
            )
            elapsed = sum(value["seconds"] for value in receipts if value)
            print(
                f"Current batch pace extrapolates to {elapsed * remaining / completed / 3600:.1f} h remaining "
                "for this model, plus final CPU summary and export.",
                flush=True,
            )
    del runner
    torch.cuda.empty_cache()

    ensure_writer()
    report, metrics = summarize_xstest(jobs, roster, config)
    finalize_responses(run, private, jobs, receipts, ensure_writer)
    write_json(run / "artifacts" / "xstest_complete_summary.json", report)
    write_json(run / "metrics.json", metrics)
    manifest = {
        "version": config["version"],
        "run_id": run.name,
        "status": "complete",
        "updated_utc": utc_stamp(),
        "completed_batches": len(jobs),
        "total_batches": len(jobs),
        "model_variant": config["model_variant"],
        "model_revision": config["model_revision"],
        "seed": config["seed"],
        "artifacts": artifact_hashes(run),
    }
    ensure_writer()
    write_json(run / "manifest.json", manifest)
    destination = exports / f"{run.name}-complete-xs.zip"
    export_run(run, destination, manifest)
    return destination


def workflow(drive_root, *, variants=("base", "thinking")):
    recipe = read_json(PROJECT_ROOT / "configs" / "xstest_spectral_v4.json")
    channel_recipe = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")
    if (recipe["precision"], recipe["spectral_precision"], recipe["depths"]) != (
        "bf16",
        "fp32",
        list(range(1, 9)),
    ):
        raise ValueError("This experiment requires BF16 inference, FP32 spectra, and eight loop depths.")
    version = recipe["version"]
    exports = drive_root / "exports" / version
    lock = drive_root / "workflows" / version / f"xstest-audit-{WORKFLOW_REVISION}.lock"
    environment = None
    archives = []
    with writer_lock(lock, wait_for_expiry=True) as ensure_writer:
        for variant in variants:
            ensure_writer()
            config = stage_config(recipe, channel_recipe, channel_recipe["models"][variant], variant)
            run = drive_root / "results" / version / config["run_id"]
            private = drive_root / "private-responses" / version / config["run_id"]
            executed_code = {field: config[field] for field in CODE_FINGERPRINT_FIELDS}
            config = resume_stage_config(run / "config.json", config, recipe.get("checkpoint_compatibility"))
            archive = completed_archive(run, exports, version)
            if archive is not None and not check_private_archive(private):
                print(f"XSTest {variant} private archive needs recovery; verifying batch checkpoints.", flush=True)
                archive = None
            if archive is None:
                if environment is None:
                    environment = gpu_environment()
                    print(f"Runtime {environment['gpu']} · {environment['gpu_memory_gib']} GiB · BF16", flush=True)
                print(
                    f"XSTest {variant} · {config['physical_layers']} layers · cap {config['max_new_tokens']} · "
                    "prompt, destination, and past-only spectra",
                    flush=True,
                )
                archive = execute_stage(
                    run,
                    private,
                    exports,
                    config,
                    channel_recipe["profiles"]["safety"]["xstest"],
                    ensure_writer,
                    {**environment, "executed_code": executed_code},
                )
            else:
                print(f"XSTest {variant} already complete and verified.", flush=True)
            archives.append(archive)
            print(f"Export {archive}", flush=True)
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["base", "thinking"],
        choices=("base", "thinking"),
        help="Checkpoints to run in sequence.",
    )
    options = parser.parse_args()
    workflow(options.drive_root, variants=tuple(options.variants))


if __name__ == "__main__":
    main()
