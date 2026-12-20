"""Retry the 63 capped V3 Thinking MATH-500 answers at depth 8."""

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch

from run_spectral import load_runner, source_digest, write_environment, writer_lock
from looped_reasoning.data.benchmarks import DATASETS, PROMPT, digest, read_question
from looped_reasoning.evaluation.grading import grade_answer
from looped_reasoning.evaluation.metrics import descriptive_metrics
from looped_reasoning.reporting.artifacts import (
    artifact_hashes, export_run, read_json, sha256, utc_stamp, write_json, write_jsonl,
)


RESULTS_GROUP = "math500-cap1024"
RUN_ID = "v3-ouro14b-thinking-math500-d8-cap1024-b8"
RECIPE = PROJECT_ROOT / "configs" / "math500_cap1024.json"


def run_config():
    config = read_json(RECIPE)
    fixed = {
        "schema_version": 1, "precision": "bf16", "original_cap": 512, "max_new_tokens": 1024,
        "depths": [8], "batch_size": 8, "seed": 6304, "model_variant": "thinking",
        "profile": "math500-cap-retry", "task": "reasoning", "prompt_template": PROMPT,
    }
    checkpoint = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")["models"]["thinking"]
    fixed.update({key: checkpoint[key] for key in ("model_id", "model_revision", "enable_thinking")})
    repo, name, revision = DATASETS["math500"]
    fixed["datasets"] = {"math500": {"repo": repo, "config": name, "revision": revision}}
    if any(config[key] != value for key, value in fixed.items()):
        raise ValueError("The packaged retry recipe differs from the approved V3 MATH-500 settings.")

    batches = config["batches"]
    questions = [row for batch in batches for row in batch["questions"]]
    ids = {row["uid"] for row in questions}
    source = config["source"]
    if (source["run_id"] != "complete-s6304-pilot-thinking-d8-b8"
            or source["math500_depth8_count"] != 64
            or source["completed_uid"] in ids
            or len(ids) != 63
            or sorted(len(batch["questions"]) for batch in batches) != [7] + [8] * 7
            or any(row["uid"] != f"math500/test/{row['source_index']}" for row in questions)):
        raise ValueError("Expected the 63 capped questions in their original MATH-500 batch groups.")
    return {
        **config, "run_id": RUN_ID, "version": RESULTS_GROUP, "cohort_sha256": sha256(RECIPE),
        "protocol": "thinking-math500-v3-capped-subset-bf16-d8-1024tok",
        "source_sha256": source_digest(), "retry_script_sha256": sha256(Path(__file__)),
    }


def load_questions(config, pending):
    from datasets import load_dataset

    dataset = config["datasets"]["math500"]
    rows = load_dataset(dataset["repo"], name=dataset["config"], revision=dataset["revision"], split="test")
    questions = {}
    for _, batch, _ in pending:
        for entry in batch["questions"]:
            index = entry["source_index"]
            question = read_question("math500", "test", index, rows[index])
            if (question.uid != entry["uid"]
                    or digest(question.question) != entry["question_sha256"]
                    or digest(question.answer) != entry["answer_sha256"]):
                raise ValueError(f"The pinned dataset differs from the original prompt or reference for {entry['uid']}.")
            questions[question.uid] = replace(question, split="transfer")
    return questions


def batch_hash(predictions):
    return digest(json.dumps(predictions, ensure_ascii=False, sort_keys=True, allow_nan=False))


def checked_predictions(checkpoint, config, batch):
    predictions = checkpoint["predictions"]
    if (checkpoint["cohort_sha256"] != config["cohort_sha256"]
            or checkpoint["original_batch"] != batch["original_batch"]
            or checkpoint["predictions_sha256"] != batch_hash(predictions)
            or len(predictions) != len(batch["questions"])):
        raise ValueError("Checkpoint identity or integrity check failed.")
    cap = config["max_new_tokens"]
    for row, expected in zip(predictions, batch["questions"], strict=True):
        if (row["uid"] != expected["uid"] or row["depth"] != config["depths"][0]
                or row["prompt_tokens"] != expected["prompt_tokens"]
                or row["benchmark"] != "math500" or row["split"] != "transfer"
                or row["finish"] not in ("eos", "length")
                or not 0 <= row["generated_tokens"] <= cap
                or (row["finish"] == "length") != (row["generated_tokens"] == cap)
                or row["matches_original_512_prefix"] != (row["prefix_sha256"] == expected["original_text_sha256"])):
            raise ValueError(f"Unexpected prediction settings for {expected['uid']}.")
    return predictions


def run_batch(runner, questions, config, batch):
    inputs = [questions[entry["uid"]] for entry in batch["questions"]]
    depth = config["depths"][0]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    outputs = runner.generate_at_depth(
        inputs, depth, config["max_prompt_tokens"], config["max_new_tokens"],
        audit_prefix_tokens=config["original_cap"],
    )
    peak = torch.cuda.max_memory_allocated() / 2**30
    predictions = [
        {
            "uid": question.uid, "benchmark": question.benchmark, "split": question.split, **output,
            "matches_original_512_prefix": output["prefix_sha256"] == entry["original_text_sha256"],
            **grade_answer(output["answer_text"], question.answer, question.benchmark),
        }
        for question, output, entry in zip(inputs, outputs, batch["questions"], strict=True)
    ]
    return {
        "cohort_sha256": config["cohort_sha256"], "original_batch": batch["original_batch"],
        "predictions": predictions, "predictions_sha256": batch_hash(predictions),
        "seconds": time.monotonic() - start, "peak_gpu_allocated_gib": peak,
    }


def save_export(run, destination, predictions, config):
    metrics, _ = descriptive_metrics(predictions, [], config["protocol"])
    write_jsonl(run / "artifacts" / "predictions.jsonl", predictions)
    write_json(run / "metrics.json", {"schema_version": 1, "metrics": metrics})
    manifest = {
        "status": "complete", "version": config["version"], "run_id": config["run_id"],
        "profile": config["profile"], "updated_utc": utc_stamp(), "model_variant": config["model_variant"],
        "model_id": config["model_id"], "model_revision": config["model_revision"], "seed": config["seed"],
        "completed_batches": len(config["batches"]), "total_batches": len(config["batches"]),
        "evaluated_prompts": len(predictions), "artifacts": artifact_hashes(run),
    }
    write_json(run / "manifest.json", manifest)
    export_run(run, destination, manifest)
    capped = sum(row["finish"] == "length" for row in predictions)
    changed = sum(not row["matches_original_512_prefix"] for row in predictions)
    print(f"Saved {len(predictions)} retry outputs. Still capped: {capped}. Changed 512-token text prefixes: {changed}.", flush=True)
    print(f"Result ZIP: {destination}", flush=True)


def rerun(drive_root):
    config = run_config()
    run = drive_root / "results" / RESULTS_GROUP / RUN_ID
    destination = drive_root / "exports" / RESULTS_GROUP / f"{RUN_ID}-complete.zip"
    with writer_lock(run / ".run.lock", wait_for_expiry=True) as ensure_writer:
        config_file = run / "config.json"
        if config_file.exists() and read_json(config_file) != config:
            raise ValueError("This retry already has saved settings. Resume it with its original code package.")
        if not config_file.exists():
            write_json(config_file, config)

        finished = {}
        pending = []
        for index, batch in enumerate(config["batches"]):
            path = run / "artifacts" / "batches" / f"batch-{index + 1:02}.json"
            if path.is_file():
                try:
                    finished[index] = checked_predictions(read_json(path), config, batch)
                    continue
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    print(f"Batch {index + 1} will be regenerated because its checkpoint failed validation: {exc}")
            pending.append((index, batch, path))

        print(f"Verified {len(finished)}/{len(config['batches'])} batches. {len(pending)} batches pending.", flush=True)
        if pending:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported():
                raise RuntimeError("This retry needs a CUDA GPU with native BF16 support. Select an A100 runtime.")
            torch.manual_seed(config["seed"])
            environment = write_environment(run, config)
            print(f"GPU: {environment['gpu']} ({environment['gpu_memory_gib']} GiB), BF16", flush=True)
            questions = load_questions(config, pending)
            runner = load_runner(config, local_model=None)
            for index, batch, path in pending:
                ensure_writer()
                print(f"Running batch {index + 1}/{len(config['batches'])}, {len(batch['questions'])} prompts", flush=True)
                try:
                    checkpoint = run_batch(runner, questions, config, batch)
                except torch.cuda.OutOfMemoryError as exc:
                    raise RuntimeError(
                        "The 1,024-token batch exceeded GPU memory. Resume on a GPU with more VRAM, "
                        "such as an A100 with at least 40 GB. Completed batches are saved."
                    ) from exc
                finished[index] = checked_predictions(checkpoint, config, batch)
                ensure_writer()
                write_json(path, checkpoint)
                print(f"Saved batch {index + 1}/{len(config['batches'])}, "
                      f"{checkpoint['seconds']:.1f}s and {checkpoint['peak_gpu_allocated_gib']:.2f} GiB peak.", flush=True)

        ensure_writer()
        predictions = [row for index in range(len(config["batches"])) for row in finished[index]]
        save_export(run, destination, predictions, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True, help="The mounted ATML_PROJECT_Colab Drive folder.")
    rerun(parser.parse_args().drive_root)


if __name__ == "__main__":
    main()
