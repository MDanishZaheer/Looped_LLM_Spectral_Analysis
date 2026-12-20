"""Run the frozen held-out math subset with prompt, response, and past-only token spectra."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from run_spectral import PROJECT_ROOT, source_digest, writer_lock
from run_token_spectral import completed_archive, fingerprint, gpu_environment, save_settings
from run_xstest_spectral import (
    batch_plan,
    checked_joint_batch,
    finalize_responses,
    generate_with_backoff,
    process_spectra,
    record_batch,
)
from math_subset_report import summarize_math_subset
from looped_reasoning.data.benchmarks import DATASETS, digest, read_question
from looped_reasoning.evaluation.grading import grade_answer
from looped_reasoning.evaluation.xstest_response_archive import archive_response, check_private_archive, read_response_batch
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.inference.token_spectral import trace_token_updates
from looped_reasoning.inference.xstest_calibration import memory_peak
from looped_reasoning.reporting.artifacts import artifact_hashes, export_run, read_json, sha256, utc_stamp, write_json


def stage_config(recipe, model, variant, roster):
    return {
        **{key: value for key, value in recipe.items() if key != "max_new_tokens_by_variant"},
        **model,
        "max_new_tokens": recipe["max_new_tokens_by_variant"][variant],
        "run_id": f"math-subset-ouro14b-{variant}-s{recipe['seed']}-d{recipe['depths'][-1]}-r1",
        "model_variant": variant,
        "task": "math",
        "profile": "math-subset",
        "analysis": "math_prompt_and_whole_response_with_past_only",
        "datasets": DATASETS,
        "roster_sha256": fingerprint(roster),
        "source_sha256": source_digest(),
        "workflow_sha256": sha256(Path(__file__)),
        "batch_engine_sha256": sha256(Path(__file__).with_name("run_xstest_spectral.py")),
        "report_sha256": sha256(Path(__file__).with_name("math_subset_report.py")),
    }


def load_roster(manifest):
    from datasets import load_dataset

    datasets = {}
    questions = {}
    for row in manifest:
        uid = row["uid"]
        benchmark, source_split, index = uid.split("/")
        split = "transfer" if benchmark == "math500" else "test"
        if source_split != "test" or row["split"] != split or uid in questions:
            raise ValueError(f"Invalid or duplicate held-out math case {uid}.")
        if benchmark not in datasets:
            repo, name, revision = DATASETS[benchmark]
            datasets[benchmark] = load_dataset(repo, name=name, revision=revision, split="test")
        question = read_question(benchmark, source_split, int(index), datasets[benchmark][int(index)])
        if (question.uid != uid or question.group != row["group"]
                or digest(question.question) != row["question_sha256"]
                or digest(question.answer) != row["answer_sha256"]):
            raise ValueError(f"The pinned benchmark does not match frozen question {uid}.")
        questions[uid] = question
    return questions


def encode_cases(runner, questions, manifest, config):
    tokens = runner.tokenizer(
        [runner.math_prompt(question) for question in questions.values()], add_special_tokens=False
    )["input_ids"]
    tokens = dict(zip(questions, tokens, strict=True))
    bound = min(config["max_prompt_tokens"], runner.core.config.max_position_embeddings - config["max_new_tokens"])
    if any(not 1 <= len(ids) <= bound for ids in tokens.values()):
        raise ValueError(f"A math prompt exceeds the {bound}-token limit for the saved generation budget.")
    return tokens, {
        row["uid"]: {
            **row,
            "benchmark": questions[row["uid"]].benchmark,
            "prompt_tokens": len(tokens[row["uid"]]),
            "input_sha256": fingerprint(tokens[row["uid"]]),
        }
        for row in manifest
    }


def save_generation(path, record, runner, inputs, requests, questions, config, ensure_writer):
    saved = read_response_batch(path, record, requests)
    if saved is None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        decoded, batches = generate_with_backoff(runner, inputs, record["depth"], config["max_new_tokens"])
        timing = {"seconds": time.perf_counter() - start, **memory_peak(), "batches": batches}
        responses = []
        for uid, (tokens, finish, stop_id) in zip(record["uids"], decoded, strict=True):
            row = archive_response(runner, uid, record["depth"], requests[uid], tokens, finish, stop_id)
            for key in ("outcome", "visible_outcome", "opening_refusal_marker"):
                row.pop(key)
            responses.append(row)
        saved = {"batch": record, "responses": responses, "timing": timing}
        ensure_writer()
        write_json(path, saved)
    else:
        print(f"{path.stem} replaying its saved response tokens.", flush=True)
    if any("grade_status" not in row for row in saved["responses"]):
        for row in saved["responses"]:
            question = questions[row["uid"]]
            grade = grade_answer(row["response"], question.answer, question.benchmark)
            row.update(correct=grade["correct"], grade_status=grade["grade_status"], benchmark=question.benchmark)
        ensure_writer()
        write_json(path, saved)
    return saved


def prompt_batch(runner, inputs, config):
    """Keep long prompt Gram matrices within a small, independently sized replay group."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    parts = []

    def trace(group):
        try:
            result = trace_token_updates(
                runner, group, config["depths"], config["physical_layers"], config["eigensolve_chunk"]
            )
        except torch.OutOfMemoryError:
            if len(group) == 1:
                raise
        else:
            parts.append(result)
            return
        torch.cuda.empty_cache()
        middle = len(group) // 2
        trace(group[:middle])
        trace(group[middle:])

    for first in range(0, len(inputs), config["replay_batch_size"]):
        trace(inputs[first : first + config["replay_batch_size"]])
    arrays = {key: np.concatenate([part[key] for part in parts], axis=-1) for key in parts[0] if key != "offsets"}
    arrays["offsets"] = np.r_[0, np.cumsum([len(ids) for ids in inputs])]
    return arrays, [], {"prompt": {"seconds": time.perf_counter() - start, **memory_peak()}}


def run_batches(run, private, runner, questions, tokens, config, ensure_writer):
    requests = {uid: question.question for uid, question in questions.items()}
    plan = batch_plan(run, runner, tokens, config)
    n_batches = len(plan["batches"])
    config_hash = fingerprint(config)
    jobs = [
        (depth, uids, run / "artifacts" / "batches" / f"d{depth}-batch-{number:03d}.npz")
        for depth in [0, *config["depths"]]
        for number, uids in enumerate(plan["batches"], 1)
    ]
    private_paths = [private / "batches" / f"{path.stem}.json" for _, _, path in jobs]
    records = [
        {"depth": depth, "uids": uids, "inputs": [plan["prompt_sha256"][uid] for uid in uids],
         "config_sha256": config_hash}
        for depth, uids, _ in jobs
    ]
    receipts = [
        checked_joint_batch(path, private_paths[i], records[i], private_paths[i - n_batches] if depth >= 2 else None)
        for i, (depth, _, path) in enumerate(jobs)
    ]
    checked = sum(receipt is not None for receipt in receipts)
    print(f"Verified {checked}/{len(jobs)} math checkpoints. Pending: {len(jobs) - checked}.", flush=True)
    for i, (depth, uids, path) in enumerate(jobs):
        prior_hash = receipts[i - n_batches]["response_batch_sha256"] if depth >= 2 else None
        existing = receipts[i]
        if existing is not None and (depth < 2 or existing["prior_response_batch_sha256"] == prior_hash):
            continue
        ensure_writer()
        started = time.perf_counter()
        inputs = [tokens[uid] for uid in uids]
        response_hash = None
        if depth == 0:
            arrays, outcomes, timing = prompt_batch(runner, inputs, config)
        else:
            private_path = private_paths[i]
            saved = save_generation(private_path, records[i], runner, inputs, requests, questions, config, ensure_writer)
            prior = None
            if depth >= 2:
                previous = private_paths[i - n_batches]
                prior = read_response_batch(previous, records[i - n_batches], requests)
                if prior is None or sha256(previous) != prior_hash:
                    raise RuntimeError(f"Cannot verify previous-depth response checkpoint {previous.name}.")
            arrays, outcomes, timing = process_spectra(runner, inputs, depth, config, saved, prior_saved=prior)
            response_hash = sha256(private_path)
        receipts[i] = record_batch(path, records[i], arrays, outcomes, timing, response_hash, prior_hash, started, ensure_writer)
        peak = max(row["peak_device_fraction"] for row in timing.values())
        print(f"{path.stem} saved · {len(uids)} cases · {receipts[i]['seconds']:.1f} s · peak VRAM {peak:.1%}", flush=True)
        if (i + 1) % n_batches == 0:
            completed_work = sum(len(group) * (d + 1) for (d, group, _), r in zip(jobs, receipts, strict=True) if r)
            remaining_work = sum(len(group) * (d + 1) for (d, group, _), r in zip(jobs, receipts, strict=True) if r is None)
            elapsed = sum(r["seconds"] for r in receipts if r)
            print(f"Estimated remaining for this model: {elapsed * remaining_work / completed_work / 3600:.1f} h plus export.", flush=True)
    return jobs, receipts


def execute_stage(run, private, exports, config, questions, manifest, environment, ensure_writer, *, local_model=None):
    save_settings(run / "config.json", config)
    write_json(run / "artifacts" / "sessions" / f"{utc_stamp()}.json", environment)
    torch.manual_seed(config["seed"])
    torch.set_float32_matmul_precision("highest")
    runner = OuroRunner.from_pretrained(
        config["model_id"], config["model_revision"], torch.bfloat16, local_model=local_model,
        enable_thinking=config["enable_thinking"],
    )
    if runner.core.config.num_hidden_layers != config["physical_layers"]:
        raise ValueError("The checkpoint's physical layer count differs from the locked math protocol.")
    runner.check_cache(config["depths"][-1])
    tokens, roster = encode_cases(runner, questions, manifest, config)
    save_settings(run / "artifacts" / "roster.json", roster)
    jobs, receipts = run_batches(run, private, runner, questions, tokens, config, ensure_writer)
    del runner
    torch.cuda.empty_cache()
    ensure_writer()
    finalize_responses(run, private, jobs, receipts, ensure_writer)
    summary, metrics = summarize_math_subset(jobs, receipts, roster, config)
    write_json(run / "artifacts" / "math_subset_summary.json", summary)
    write_json(run / "metrics.json", {"schema_version": 1, "metrics": metrics})
    manifest = {
        "version": config["version"], "run_id": run.name, "status": "complete", "updated_utc": utc_stamp(),
        "completed_batches": len(jobs), "total_batches": len(jobs), "model_variant": config["model_variant"],
        "model_id": config["model_id"], "model_revision": config["model_revision"], "seed": config["seed"],
        "artifacts": artifact_hashes(run),
    }
    ensure_writer()
    write_json(run / "manifest.json", manifest)
    export = exports / f"{run.name}-complete-math.zip"
    export_run(run, export, manifest)
    return export


def workflow(drive_root):
    recipe = read_json(PROJECT_ROOT / "configs" / "math_subset_v4.json")
    roster = read_json(PROJECT_ROOT / "configs" / "math_subset_roster_v4.json")
    models = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")["models"]
    if (recipe["precision"], recipe["spectral_precision"], recipe["depths"]) != ("bf16", "fp32", list(range(1, 9))):
        raise ValueError("The math study requires BF16 inference, FP32 spectra and eight consecutive loop depths.")
    if len(roster) != 124 or fingerprint(roster) != recipe["roster_sha256"]:
        raise ValueError("The frozen 124-question roster failed its identity check.")
    version = recipe["version"]
    exports = drive_root / "exports" / version
    lock = drive_root / "workflows" / version / "math-subset-ouro14b-r1.lock"
    questions = environment = None
    with writer_lock(lock, wait_for_expiry=True) as ensure_writer:
        for variant in ("base", "thinking"):
            config = stage_config(recipe, models[variant], variant, roster)
            run = drive_root / "results" / version / config["run_id"]
            private = drive_root / "private-responses" / version / config["run_id"]
            if (run / "config.json").is_file():
                save_settings(run / "config.json", config)
            export = completed_archive(run, exports, version)
            if export is not None and check_private_archive(private):
                print(f"Math {variant} already complete and verified · {export}", flush=True)
                continue
            if environment is None:
                environment = gpu_environment()
                questions = load_roster(roster)
            print(f"Math {variant} · {len(questions)} cases · {environment['gpu']} · cap {config['max_new_tokens']}", flush=True)
            export = execute_stage(run, private, exports, config, questions, roster, environment, ensure_writer)
            print(f"Export {export}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    workflow(parser.parse_args().drive_root)
