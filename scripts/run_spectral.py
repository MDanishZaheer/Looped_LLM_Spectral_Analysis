"""Run or resume the initial Ouro spectral study on a Colab GPU."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch

from looped_reasoning.data.benchmarks import BASE_PROMPT, DATASETS, PROMPT, load_benchmarks, select_questions
from looped_reasoning.data.safety import SAFETY_ASSISTANT_PREFIX, SAFETY_PROMPT, XSTEST, load_xstest
from looped_reasoning.evaluation.grading import grade_answer
from looped_reasoning.evaluation.metrics import descriptive_metrics
from looped_reasoning.evaluation.layer_readouts import summarize_layer_readout
from looped_reasoning.evaluation.safety import evaluate_safety
from looped_reasoning.evaluation.spectral_study import analyze_saved_run
from looped_reasoning.features.representations import pack_layer_states, unpack_layer_states
from looped_reasoning.features.spectral import gradient_rows, layer_update_gram, layer_window_spectra, transition_rows
from looped_reasoning.inference.layer_readout import (
    REFERENCE_ASSISTANT_PREFIX, REFERENCE_PROMPT, REFERENCE_TARGET, math_layer_readout,
)
from looped_reasoning.inference.jacobian import run_jacobian_probe, select_probe_prompts
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.inference.safety import trace_safety
from looped_reasoning.inference.throughput import (
    ACTIVITY_TARGET, BatchCalibrationError, GpuActivity, autotune_batch, prompt_lengths, summarize_prompt_budget,
)
from looped_reasoning.predictors.transition import run_predictors
from looped_reasoning.reporting.accuracy import save_accuracy_figures
from looped_reasoning.reporting.artifacts import (
    artifact_hashes, atomic_file, export_run, identifier, read_json, sha256, utc_stamp, write_json, write_jsonl,
)
from looped_reasoning.reporting.figures import save_diagnostics
from looped_reasoning.reporting.layers import save_layer_figures, summarize_layers
from looped_reasoning.reporting.layer_readouts import save_layer_readout_figures
from looped_reasoning.reporting.spectral_study import save_jacobian_figure
from looped_reasoning.reporting.performance import save_gpu_activity
from looped_reasoning.reporting.safety import save_safety_figure
from looped_reasoning.reporting.style import require_figure_font


# The immediately preceding Version 3 package uses the same checkpoint and scoring schema.
PREVIOUS_V3_SOURCE = "18793dad339d94260b6240906fea0bc6ced5855672a346e453ab20352676571e"
FRESH_LAUNCH_V3_SOURCE = "b8284eb3e814f275bf338d12b5ef971ed403826ed428aa322fbbe38fba8e2153"
RESUME_V3_SOURCE = "7ff28f1da5c7431d4024f5acf16ff5bd34e6740508c9ad4f01ea1118884798a3"
V3_COMPATIBLE_SOURCES = (FRESH_LAUNCH_V3_SOURCE, RESUME_V3_SOURCE)
CHECKPOINT_FORMAT_ERRORS = (BadZipFile, EOFError, zlib.error, ValueError, KeyError, TypeError, IndexError, AttributeError)
LOCK_HEARTBEAT_SECONDS = 15
LOCK_EXPIRY_SECONDS = 120


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--version", required=True, type=identifier)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run-id", type=identifier)
    selection.add_argument("--new-run", action="store_true", help="Start a fresh run even if a compatible unfinished run exists.")
    parser.add_argument("--run-id-file", type=Path, help="Write the selected run ID for the Colab notebook.")
    parser.add_argument("--profile", choices=("smoke", "pilot", "safety-smoke", "safety"), default="smoke")
    parser.add_argument("--model-variant", choices=("base", "thinking"), default="base")
    parser.add_argument("--max-depth", type=int, choices=(6, 8), help="Observe every recurrence up to this depth.")
    parser.add_argument("--local-model", type=Path, help="Use a verified local copy of the pinned Ouro checkpoint.")
    parser.add_argument("--batch-size", type=int, default=0, help="Set zero to benchmark batch sizes on the assigned GPU.")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--max-minutes", type=float, default=0, help="Pause after a completed batch. Zero disables the timer.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--recover-lock", action="store_true", help="Clear a stale lock after verifying the previous runtime stopped.")
    parser.add_argument("--wait-for-expired-lock", action="store_true", help="Wait for an abandoned writer lease to expire.")
    options = parser.parse_args()
    if options.batch_size < 0 or not np.isfinite(options.max_minutes) or options.max_minutes < 0:
        parser.error("Batch size and max minutes must be nonnegative, with finite max minutes.")
    if options.resume and options.run_id is None:
        parser.error("--resume requires --run-id.")
    return options


def source_digest():
    files = [
        *PROJECT_ROOT.glob("src/**/*.py"),
        PROJECT_ROOT / "scripts" / "run_spectral.py",
        PROJECT_ROOT / "ATML_PROJECT_Colab" / "requirements.txt",
    ]
    entries = "\n".join(f"{file.relative_to(PROJECT_ROOT).as_posix()} {sha256(file)}" for file in sorted(files))
    return hashlib.sha256(entries.encode()).hexdigest()


def resolve_configuration(options):
    recipe = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")
    model_variant = options.model_variant
    model = recipe.pop("models")[model_variant]
    profiles = recipe.pop("profiles")
    profile = profiles[options.profile]
    followup = {"smoke": "pilot", "safety-smoke": "safety"}.get(options.profile)
    calibration = {"profile": followup, **profiles[followup]} if followup and options.batch_size == 0 else None
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-enabled ATML environment or select a GPU runtime in Colab.")
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    precision = ("bf16" if bf16 else "fp16") if options.precision == "auto" else options.precision
    if precision == "bf16" and not bf16:
        raise RuntimeError("The selected GPU needs FP16 for this workload.")
    max_depth = getattr(options, "max_depth", None)
    depths = recipe["depths"] if max_depth is None else list(range(1, max_depth + 1))
    if depths != list(range(1, len(depths) + 1)) or not 3 <= recipe["window"] <= len(depths) - 2:
        raise ValueError("Use consecutive depths starting at one with an eligible spectral window of at least three.")
    is_safety = "xstest" in profile
    thinking_math = model["enable_thinking"] and not is_safety
    math_prompt = PROMPT if thinking_math else BASE_PROMPT
    math_prefix = "<think>\n" if thinking_math else None
    datasets = {"xstest": XSTEST} if is_safety else {
        key: {"repo": repo, "config": config, "revision": revision}
        for key, (repo, config, revision) in DATASETS.items()
    }
    protocol = f"{model_variant}-layer-spectral-{options.profile}-{precision}-d{depths[-1]}"
    if not is_safety:
        protocol += f"-{profile['max_new_tokens']}tok"
    return {
        **recipe, **model, **profile, "model_variant": model_variant,
        "profile": options.profile, "version": options.version, "run_id": options.run_id,
        "depths": depths,
        "precision": precision, "requested_batch_size": options.batch_size,
        "followup_calibration": calibration,
        "task": "safety" if is_safety else "reasoning",
        "prompt_template": SAFETY_PROMPT if is_safety else math_prompt,
        "chat_template_enable_thinking": thinking_math,
        "assistant_prefix": SAFETY_ASSISTANT_PREFIX if is_safety else math_prefix,
        "layer_reference_prompt": None if is_safety else REFERENCE_PROMPT,
        "layer_reference_assistant_prefix": None if is_safety else REFERENCE_ASSISTANT_PREFIX,
        "layer_reference_target": None if is_safety else REFERENCE_TARGET,
        "datasets": datasets,
        "source_sha256": source_digest(),
        "protocol": protocol,
    }


def write_environment(run, config):
    packages = ("torch", "transformers", "numpy", "scikit-learn", "matplotlib")
    packages += ("huggingface-hub",) if config["task"] == "safety" else ("datasets", "math-verify")
    environment = {
        "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "cuda": torch.version.cuda, "precision": config["precision"],
        "runner_source_sha256": source_digest(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
    records = run / "artifacts" / "sessions"
    write_json(records / f"{utc_stamp()}.json", environment)
    if not (run / "environment.txt").exists():
        with atomic_file(run / "environment.txt") as stream:
            stream.write(json.dumps(environment, indent=2))
            stream.write("\n")
    return environment


def infer_batch(questions, runner, config):
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    if config["task"] == "safety":
        trace = trace_safety(runner, questions, config["depths"], config["max_prompt_tokens"])
    else:
        trace = runner.trace(questions, config["depths"], config["max_prompt_tokens"], config["max_new_tokens"])
        if config.get("layer_readout"):
            context = min(config["max_prompt_tokens"] + config["max_new_tokens"],
                          runner.core.config.max_position_embeddings)
            trace.layer_readout = math_layer_readout(runner, questions, config["depths"], context)
    payload = {
        "ids": [question.uid for question in questions],
        "predictions": trace.observations,
        "seconds": time.monotonic() - start,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    return trace, payload


def save_batch(path, questions, trace, payload, config, ensure_writer=None):
    if ensure_writer is not None:
        ensure_writer()
    saved = validated_checkpoint(path, questions, config, quarantine=True)
    if saved is not None:
        return saved
    expected_layers = (*trace.states.shape[:2], config["physical_layers"], trace.states.shape[-1])
    if trace.layer_states.shape != expected_layers:
        raise ValueError("The captured physical layer states have an unexpected shape.")
    spectra = layer_window_spectra(trace.layer_states, config["window"])
    sampled = np.asarray([index for index, question in enumerate(questions) if question.gradient], dtype=np.int32)
    highest = {}
    if config.get("retain_highest_layer_states"):
        highest = {
            "highest_layer_depth": np.asarray(config["depths"][-1]),
            "highest_layer_states": trace.layer_states[:, -1],
        }
    readout = {}
    if config.get("layer_readout"):
        if trace.layer_readout is None:
            raise ValueError("The batch is missing the configured layer readout.")
        vectors = trace.layer_readout.get("states", trace.layer_states)
        readout = {f"readout_{key}": value for key, value in trace.layer_readout.items() if key != "states"}
        readout["readout_layer_gram"] = layer_update_gram(vectors, axis=2)
        readout["readout_depth_gram"] = layer_update_gram(vectors, axis=1)
    if config.get("layer_transition_study") and config["task"] == "reasoning":
        # Use the original generation prompt, before any reference answer is supplied.
        readout["prompt_depth_gram"] = layer_update_gram(trace.layer_states, axis=1)
        readout["prompt_layer_gram"] = layer_update_gram(trace.layer_states, axis=2)
    if config.get("retain_full_layer_states"):
        readout["full_layer_states"] = pack_layer_states(trace.layer_states, config["precision"])
    try:
        with atomic_file(path, "wb") as stream:
            np.savez_compressed(
                stream, payload=np.asarray(json.dumps(payload, ensure_ascii=False, allow_nan=False)),
                states=trace.states, gradients=trace.gradients,
                layer_energy=spectra.astype(np.float32),
                layer_depths=np.asarray(config["depths"][config["window"]:]),
                sampled_layer_indices=sampled, sampled_layer_states=trace.layer_states[sampled],
                **highest,
                **readout,
            )
            if ensure_writer is not None:
                ensure_writer()
    except FileExistsError:
        # A mounted Drive can report an existing destination if publication was retried.
        saved = validated_checkpoint(path, questions, config, quarantine=False)
        if saved is None:
            raise
        return saved
    return payload


def load_batch(path, questions, config):
    depths, window = config["depths"], config["window"]
    with np.load(path, allow_pickle=False) as checkpoint:
        payload = json.loads(checkpoint["payload"].item())
        states = checkpoint["states"]
        gradients = checkpoint["gradients"]
        layer_energy = checkpoint["layer_energy"]
        layer_depths = checkpoint["layer_depths"].tolist()
        sampled_indices = checkpoint["sampled_layer_indices"]
        sampled_states = checkpoint["sampled_layer_states"]
        if config.get("retain_full_layer_states"):
            stored = checkpoint["full_layer_states"]
            shape = (len(questions), len(depths), config["physical_layers"], states.shape[-1])
            if stored.shape != shape or stored.dtype not in (np.uint16, np.float16, np.float32):
                raise ValueError(f"Invalid full layer-state format in {path.name}.")
            if not np.isfinite(unpack_layer_states(stored)).all():
                raise ValueError(f"Non-finite full layer states in {path.name}.")
        if config.get("layer_transition_study") and config["task"] == "reasoning":
            prompt_gram = checkpoint["prompt_depth_gram"]
            expected_gram = (len(questions), config["physical_layers"], len(depths) - 1, len(depths) - 1)
            if prompt_gram.shape != expected_gram or not np.isfinite(prompt_gram).all():
                raise ValueError(f"Incomplete or invalid generation-prompt spectra in {path.name}.")
            if config.get("retain_full_layer_states"):
                within = checkpoint["prompt_layer_gram"]
                updates = config["physical_layers"] - 1
                if within.shape != (len(questions), len(depths), updates, updates) or not np.isfinite(within).all():
                    raise ValueError(f"Invalid within-pass generation-prompt spectra in {path.name}.")
        if config.get("layer_readout"):
            items, layers, steps = len(questions), config["physical_layers"], len(depths)
            shapes = {
                "score": (items, steps, layers),
                "layer_gram": (items, steps, layers - 1, layers - 1),
                "depth_gram": (items, layers, steps - 1, steps - 1),
            }
            if config["task"] == "reasoning":
                shapes["token_accuracy"] = shapes["first_token"] = shapes["score"]
            readout = {key: checkpoint[f"readout_{key}"] for key in shapes}
            if any(readout[key].shape != shape or not np.isfinite(readout[key]).all() for key, shape in shapes.items()):
                raise ValueError(f"Incomplete or invalid layer readout in {path.name}.")
            payload["layer_readout"] = readout
        if config.get("retain_highest_layer_states"):
            highest_states = checkpoint["highest_layer_states"]
            if (
                checkpoint["highest_layer_depth"].item() != depths[-1]
                or highest_states.shape != (len(questions), config["physical_layers"], states.shape[-1])
                or not np.isfinite(highest_states).all()
            ):
                raise ValueError(f"Incomplete or invalid highest-depth layer vectors in {path.name}.")
    if payload["ids"] != [question.uid for question in questions]:
        raise ValueError(f"Question roster mismatch in {path.name}.")
    if any([record["depth"] for record in rows] != depths for rows in payload["predictions"]):
        raise ValueError(f"Depth mismatch in {path.name}.")
    if (
        len(payload["predictions"]) != len(questions) or states.ndim != 3
        or states.shape[:2] != (len(questions), len(depths)) or states.shape != gradients.shape
        or not np.isfinite(states).all() or not np.isfinite(gradients).all()
    ):
        raise ValueError(f"Incomplete or invalid states in {path.name}.")
    expected_layers = (len(questions), len(depths) - window, config["physical_layers"], 2, window)
    if (
        layer_energy.shape != expected_layers or layer_depths != depths[window:]
        or not np.isfinite(layer_energy).all() or (layer_energy < 0).any()
    ):
        raise ValueError(f"Incomplete or invalid layer energy spectra in {path.name}.")
    expected_indices = [index for index, question in enumerate(questions) if question.gradient]
    expected_samples = (len(expected_indices), len(depths), config["physical_layers"], states.shape[-1])
    if (
        sampled_indices.tolist() != expected_indices or sampled_states.shape != expected_samples
        or not np.isfinite(sampled_states).all()
    ):
        raise ValueError(f"Incomplete or invalid sampled layer vectors in {path.name}.")
    for key in ("seconds", "peak_gpu_allocated_gib"):
        if not np.isfinite(payload[key]) or payload[key] < 0:
            raise ValueError(f"Invalid {key} in {path.name}.")
    return payload, states, gradients, layer_energy


def validated_checkpoint(path, batch, config, *, quarantine):
    try:
        return load_batch(path, batch, config)[0]
    except FileNotFoundError:
        return None
    except CHECKPOINT_FORMAT_ERRORS as error:
        if quarantine:
            rejected = path.with_name(f".{path.name}.{utc_stamp()}.invalid")
            path.rename(rejected)
            print(f"Checkpoint {path.name} failed validation ({error}). Saved as {rejected.name}.", flush=True)
        return None


def pending_batches(paths, batches, config):
    jobs = []
    reused = 0
    recovered = 0
    for index, (path, batch) in enumerate(zip(paths, batches, strict=True), start=1):
        if validated_checkpoint(path, batch, config, quarantine=True) is not None:
            reused += 1
            continue
        for part in sorted(path.parent.glob(f".{path.name}.*.part"), reverse=True):
            if validated_checkpoint(part, batch, config, quarantine=False) is not None:
                try:
                    part.replace(path)
                except FileExistsError:
                    if validated_checkpoint(path, batch, config, quarantine=False) is None:
                        raise
                print(f"Recovered fully written checkpoint {path.name} from a staged file.", flush=True)
                recovered += 1
                break
        else:
            jobs.append((index, path, batch))
    next_batch = f" · next batch {jobs[0][0]}" if jobs else ""
    print(f"Checkpoints · {reused + recovered}/{len(batches)} complete · verified and skipped {reused} "
          f"· recovered {recovered} · pending {len(jobs)}{next_batch}", flush=True)
    return jobs


def make_batch_plan(questions, runner, config, calibration_questions=None):
    safety = config["task"] == "safety"
    lengths = prompt_lengths(runner, questions, safety)
    context_tokens = runner.core.config.max_position_embeddings
    budget = summarize_prompt_budget(questions, lengths, config, context_tokens)
    if budget["over_limit"]:
        raise ValueError(
            f"{budget['profile']} has inputs above its {budget['prompt_limit_tokens']}-token prompt limit: "
            f"{budget['over_limit']}"
        )
    token_budgets = [budget]
    requested = config["requested_batch_size"]
    followup = config.get("followup_calibration")
    recommendation = None
    if requested:
        tuning = {"batch_size": requested, "candidates": []}
    elif calibration_questions is not None:
        target_lengths = prompt_lengths(runner, calibration_questions, safety)
        target_config = {**config, **followup}
        target_budget = summarize_prompt_budget(calibration_questions, target_lengths, target_config, context_tokens)
        token_budgets.append(target_budget)
        try:
            if target_budget["over_limit"]:
                raise BatchCalibrationError(
                    f"Inputs above the {target_budget['prompt_limit_tokens']}-token prompt limit: "
                    f"{target_budget['over_limit']}"
                )
            tuning = autotune_batch(runner, calibration_questions, target_lengths, target_config)
        except BatchCalibrationError as error:
            print(f"Could not recommend a batch for {followup['profile']}. {error} Calibrating smoke only.", flush=True)
            tuning = autotune_batch(runner, questions, lengths, config)
        else:
            recommendation = {
                "profile": followup["profile"], "batch_size": tuning["batch_size"],
                "gpu": torch.cuda.get_device_name(0), "precision": config["precision"],
                "model_variant": config["model_variant"],
                "max_depth": target_config["depths"][-1],
            }
            if not safety:
                recommendation["max_new_tokens"] = followup["max_new_tokens"]
            print(f"Recommended BATCH_SIZE for {followup['profile']}: {tuning['batch_size']}", flush=True)
    else:
        tuning = autotune_batch(runner, questions, lengths, config)
    size = min(tuning["batch_size"], len(questions))
    # Similar prompt lengths reduce padding. The benchmark key groups related decode workloads.
    ordered = sorted(questions, key=lambda q: (q.benchmark, lengths[q.uid], q.uid))
    return {
        "batch_size": size, "tuning": tuning, "followup_recommendation": recommendation,
        "token_budgets": token_budgets,
        "batches": [
            [question.uid for question in ordered[index:index + size]]
            for index in range(0, len(ordered), size)
        ],
    }


def planned_batches(plan, questions):
    lookup = {question.uid: question for question in questions}
    batches = plan["batches"]
    ordered = [uid for batch in batches for uid in batch]
    if sorted(ordered) != sorted(lookup) or any(not 1 <= len(batch) <= plan["batch_size"] for batch in batches):
        raise ValueError("The saved batch plan does not match the question roster.")
    return [[lookup[uid] for uid in batch] for batch in batches]


def checkpoint_rows(run, batches, config, timing, layer_records, readout_records):
    trace_dir = run / "artifacts" / "traces"
    for index, batch in enumerate(batches):
        payload, states, gradient_vectors, layer_energy = load_batch(trace_dir / f"batch-{index:05}.npz", batch, config)
        timing.append({"questions": len(batch), "seconds": payload["seconds"], "peak_gpu_allocated_gib": payload["peak_gpu_allocated_gib"]})
        if config.get("layer_readout"):
            for example, question in enumerate(batch):
                readout_records.append((question, {key: values[example] for key, values in payload["layer_readout"].items()}))
        for question, observations, state, gradient, energy in zip(
            batch, payload["predictions"], states, gradient_vectors, layer_energy, strict=True,
        ):
            if config["task"] == "reasoning":
                observations = [
                    {**row, **grade_answer(row.get("answer_text", row["text"]), question.answer, question.benchmark)}
                    for row in observations
                ]
            layer_records.append((question, observations, energy))
            yield question, observations, state, gradient


def evaluate_trace(run, batches, config):
    timing = []
    layer_records = []
    readout_records = []
    traces = checkpoint_rows(run, batches, config, timing, layer_records, readout_records)
    artifacts = run / "artifacts"
    if config["task"] == "safety":
        summary, decisions, counts, spectra, gradients = evaluate_safety(traces, config)
        write_jsonl(artifacts / "safety_decisions.jsonl", decisions)
        write_jsonl(artifacts / "safety_spectra.jsonl", spectra)
        details = {"safety": {"prompts_by_label": config["xstest"], "transition_counts": counts}}
        save_safety_figure(run / "figures" / "xstest_decisions.png", summary)
        print("XSTest counterbalanced decision summaries saved.", flush=True)
    else:
        predictions = []
        transitions = []
        gradients = []
        for question, observations, state, gradient in traces:
            predictions.extend(
                {"uid": question.uid, "benchmark": question.benchmark, "split": question.split, **record}
                for record in observations
            )
            transitions.extend(transition_rows(question, observations, state, config["window"]))
            gradients.extend(gradient_rows(question, config["depths"], state, gradient))
        summary, counts = descriptive_metrics(predictions, transitions, config["protocol"])
        scores, forecasts, models = run_predictors(transitions, config["protocol"], config["seed"], config["bootstrap_repeats"])
        summary.extend(scores)
        write_jsonl(artifacts / "predictions.jsonl", predictions)
        write_jsonl(artifacts / "transitions.jsonl", transitions)
        write_jsonl(artifacts / "predictor_scores.jsonl", forecasts)
        details = {"transition_counts": counts, "predictors": models}
        save_diagnostics(run / "figures", forecasts, transitions, gradients, models["paired_deltas"])
        print("Predictor comparison", models["status"], sep=" · ", flush=True)
    total_seconds = sum(item["seconds"] for item in timing)
    examples = sum(item["questions"] for item in timing)
    questions = examples // 2 if config["task"] == "safety" else examples
    layer_summary = summarize_layers(layer_records, config["depths"], config["window"], config["task"] == "safety")
    write_json(artifacts / "layer_spectra.json", layer_summary)
    save_layer_figures(run / "figures", layer_summary)
    if readout_records:
        readout_summary = summarize_layer_readout(readout_records, config)
        write_json(artifacts / "layer_readout.json", readout_summary)
        save_layer_readout_figures(run / "figures", readout_summary)
        details["layer_readout"] = {"summary": "artifacts/layer_readout.json"}
    write_jsonl(artifacts / "gradient_summary.jsonl", gradients)
    batch_plan = read_json(artifacts / "batch_plan.json")
    write_json(artifacts / "analysis.json", {
        **details,
        "gpu_performance": {
            "batch_size": batch_plan["batch_size"],
            "followup_recommendation": batch_plan.get("followup_recommendation"),
            "sessions": [
                {key: value for key, value in read_json(path).items() if key != "activity_samples"}
                for path in sorted((artifacts / "gpu_performance").glob("*.json"))
            ],
        },
        "layer_analysis": {
            "physical_layers": config["physical_layers"], "depths": config["depths"][config["window"]:],
            "observed_depths": config["depths"], "highest_layer_depth": config["depths"][-1],
            "summary": "artifacts/layer_spectra.json",
        },
        "timing": {
            "questions": questions, "scored_inputs": examples, "batch_seconds": total_seconds,
            "seconds_per_question": total_seconds / questions,
            "peak_gpu_allocated_gib": max(item["peak_gpu_allocated_gib"] for item in timing),
        },
    })
    write_json(run / "metrics.json", {"schema_version": 1, "metrics": summary})
    save_accuracy_figures(run / "figures", summary)
    print(f"Observed {total_seconds / questions:.2f}s per question.")


def persist_manifest(run, config, status, done, total, error=None):
    manifest = {
        "version": config["version"], "run_id": config["run_id"], "status": status,
        "updated_utc": utc_stamp(), "completed_batches": done, "total_batches": total,
        "model_variant": config["model_variant"], "model_id": config["model_id"],
        "model_revision": config["model_revision"], "seed": config["seed"],
        "datasets": config["datasets"], "source_sha256": config["source_sha256"], "error": error,
        "artifacts": artifact_hashes(run),
    }
    write_json(run / "manifest.json", manifest)
    return manifest


def load_runner(config, local_model):
    dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    if local_model is not None:
        for name, digest in config["model_files_sha256"].items():
            if sha256(local_model / name) != digest:
                raise ValueError(f"Local model file {name} does not match {config['model_id']} at the pinned revision.")
    runner = OuroRunner.from_pretrained(
        config["model_id"], config["model_revision"], dtype, local_model, enable_thinking=config["enable_thinking"],
    )
    if config["task"] == "reasoning":
        runner.check_cache(config["depths"][-1])
    return runner


def run_inference(run, jobs, total, runner, config, options, started, ensure_writer=None):
    if not jobs:
        return
    written = 0
    begin = time.monotonic()

    def report_save(index, future):
        saved = future.result()
        print(f"Batch {index}/{total} saved · {saved['seconds']:.1f}s · {saved['peak_gpu_allocated_gib']:.2f} GiB peak", flush=True)

    with GpuActivity() as sampler, ThreadPoolExecutor(max_workers=1) as checkpoint_writer:
        pending = None
        for index, path, batch in jobs:
            if options.max_minutes and time.monotonic() - started >= options.max_minutes * 60:
                break
            if pending is not None and pending[1].done():
                report_save(*pending)
                pending = None
            trace, payload = infer_batch(batch, runner, config)
            if pending is not None:
                report_save(*pending)
            pending = (index, checkpoint_writer.submit(save_batch, path, batch, trace, payload, config, ensure_writer))
            written += len(batch)
        if pending is not None:
            report_save(*pending)
    if written:
        session = utc_stamp()
        utilization = sampler.summary(begin)
        readings = sampler.readings(begin)
        write_json(run / "artifacts" / "gpu_performance" / f"{session}.json", {
            **utilization, "scored_inputs": written, "pipeline_seconds": time.monotonic() - begin,
            "activity_samples": readings, "target_gpu_busy_pct": ACTIVITY_TARGET,
        })
        save_gpu_activity(run / "figures" / f"gpu_activity_{session}.png", readings, ACTIVITY_TARGET)
        print("GPU activity", utilization, sep=" · ", flush=True)


def work(run, config, options, started, ensure_writer=None):
    followup = config.get("followup_calibration")
    if config["task"] == "safety":
        questions = load_xstest(config["xstest"], config["seed"], config["gradient_examples_per_class"])
        roster = [question.roster_entry() for question in questions]
    else:
        data = load_benchmarks()
        questions = select_questions(data, config, config["seed"], config["gradient_examples_per_benchmark"])
        roster = [{"uid": question.uid, **asdict(question)} for question in questions]
    question_manifest = run / "artifacts" / "questions.jsonl"
    if question_manifest.exists():
        stored = [json.loads(line) for line in question_manifest.read_text(encoding="utf-8").splitlines()]
        if stored != roster:
            raise ValueError("The pinned roster differs from the existing run.")
    else:
        write_jsonl(question_manifest, roster)
    trace_dir = run / "artifacts" / "traces"
    runner = None
    batches = []
    paths = []
    try:
        plan_path = run / "artifacts" / "batch_plan.json"
        if plan_path.exists():
            plan = read_json(plan_path)
        else:
            for staged in sorted(plan_path.parent.glob(f".{plan_path.name}.*.part"), reverse=True):
                try:
                    plan = read_json(staged)
                    planned_batches(plan, questions)
                except (ValueError, KeyError, TypeError):
                    continue
                staged.replace(plan_path)
                print("Recovered the saved batch plan from a staged file.", flush=True)
                break
        if not plan_path.exists():
            if next(trace_dir.glob("*batch-*.npz*"), None) is not None:
                raise ValueError("Checkpoints exist but their batch plan is missing. Restore artifacts/batch_plan.json from Drive.")
            runner = load_runner(config, options.local_model)
            calibration_questions = None
            if followup:
                if config["task"] == "safety":
                    calibration_questions = load_xstest(
                        followup["xstest"], config["seed"], followup["gradient_examples_per_class"],
                    )
                else:
                    calibration_questions = select_questions(
                        data, followup, config["seed"], followup["gradient_examples_per_benchmark"],
                    )
            plan = make_batch_plan(questions, runner, config, calibration_questions)
            write_json(plan_path, plan)
        batches = planned_batches(plan, questions)
        paths = [trace_dir / f"batch-{index:05}.npz" for index in range(len(batches))]
        print(f"Resolved batch size {plan['batch_size']} · {len(batches)} batches", flush=True)
        jobs = pending_batches(paths, batches, config)
        if jobs and runner is None and (not options.max_minutes or time.monotonic() - started < options.max_minutes * 60):
            runner = load_runner(config, options.local_model)
        run_inference(run, jobs, len(batches), runner, config, options, started, ensure_writer)
        if ensure_writer is not None:
            ensure_writer()
        done = sum(path.is_file() for path in paths)
        if done < len(batches):
            return persist_manifest(run, config, "partial", done, len(batches))
        evaluate_trace(run, batches, config)
        if config.get("layer_transition_study") and config["profile"] in ("pilot", "safety"):
            study = analyze_saved_run(run, run / "artifacts", run / "figures")
            print(f"Layer-wise transition comparison · {study['transition_comparison']['status']}", flush=True)
            del study
            if config.get("jacobian_iterations"):
                if runner is None:
                    runner = load_runner(config, options.local_model)
                torch.cuda.empty_cache()
                selected = select_probe_prompts(runner, questions, config["task"], per_group=1)
                jacobian = run_jacobian_probe(
                    runner, selected, config, run / "artifacts" / "jacobian.json", config["jacobian_iterations"],
                    scope="last-token", allow_partial=True, direction_path=run / "artifacts" / "spectral_directions.npz",
                    deadline=started + options.max_minutes * 60 if options.max_minutes else None,
                )
                save_jacobian_figure(run / "figures" / "jacobian.png", jacobian)
                print(f"Jacobian diagnostic · {jacobian['status']}", flush=True)
                if jacobian["status"] == "paused":
                    return persist_manifest(run, config, "partial", done, len(batches))
    except (Exception, KeyboardInterrupt) as error:
        if ensure_writer is not None:
            ensure_writer()
        done = sum(path.is_file() for path in paths)
        persist_manifest(run, config, "interrupted" if isinstance(error, KeyboardInterrupt) else "failed", done, len(batches), str(error))
        raise
    if ensure_writer is not None:
        ensure_writer()
    return persist_manifest(run, config, "complete", done, len(batches))


def select_run(options):
    root = options.drive_root / "results" / options.version
    if options.run_id is not None:
        run = root / options.run_id
        if options.resume and not run.is_dir():
            raise FileNotFoundError(f"Resume requested for a missing run: {run}")
        return run

    recipe = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")
    max_depth = options.max_depth or recipe["depths"][-1]
    prefix = f"{options.profile}-{options.model_variant}-d{max_depth}-"
    if not options.new_run:
        source = source_digest()
        exports = options.drive_root / "exports" / options.version
        for candidate in sorted(root.glob(f"{prefix}*"), reverse=True):
            config_path = candidate / "config.json"
            if not config_path.is_file():
                continue
            stored = read_json(config_path)
            if (stored.get("seed") != recipe["seed"]
                    or stored.get("source_sha256") not in (source, *V3_COMPATIBLE_SOURCES)):
                continue
            manifest_path = candidate / "manifest.json"
            if manifest_path.is_file() and read_json(manifest_path).get("status") == "complete":
                if next(exports.glob(f"{candidate.name}-complete-*.zip"), None) is not None:
                    continue
            options.run_id = identifier(candidate.name)
            return candidate
    options.run_id = identifier(f"{prefix}{utc_stamp()}")
    return root / options.run_id


def run_configuration(run, options):
    config_path = run / "config.json"
    if not config_path.exists():
        if (run / "artifacts").is_dir():
            raise ValueError("Saved artifacts exist without config.json. Restore the run config from Drive.")
        config = resolve_configuration(options)
        write_json(config_path, config)
        return config

    saved = read_json(config_path)
    options.profile = saved["profile"]
    options.model_variant = saved["model_variant"]
    options.max_depth = saved["depths"][-1]
    options.precision = saved["precision"]
    options.batch_size = saved["requested_batch_size"]
    current = resolve_configuration(options)
    if saved.get("source_sha256") == PREVIOUS_V3_SOURCE and saved.get("seed") == 42:
        current.update(source_sha256=PREVIOUS_V3_SOURCE, seed=42, max_prompt_tokens=512)
        if current["followup_calibration"] is not None:
            current["followup_calibration"].pop("max_prompt_tokens", None)
    elif saved.get("source_sha256") in V3_COMPATIBLE_SOURCES and saved.get("seed") == current["seed"]:
        current["source_sha256"] = saved["source_sha256"]
    if saved != current:
        changed = sorted(key for key in saved.keys() | current.keys() if saved.get(key) != current.get(key))
        raise ValueError(f"Saved run differs from this package ({', '.join(changed)}). Use its original package or start a new run.")
    print(f"Resuming {options.run_id} with its saved {saved['profile']} settings and seed {saved['seed']}.", flush=True)
    return saved


def recover_run_lock(lock, *, previous_runtime_ended):
    try:
        recorded_owner = lock.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    try:
        owner = json.loads(recorded_owner)
    except ValueError:
        owner = {}
    if (os.name == "posix" and isinstance(owner, dict) and owner.get("host") == platform.node()
            and isinstance(owner.get("pid"), int) and owner["pid"] > 0):
        try:
            os.kill(owner["pid"], 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            if previous_runtime_ended:
                raise RuntimeError("The writer lock still has a live process on this runtime.") from None
            return
        else:
            if previous_runtime_ended:
                raise RuntimeError("The writer lock still has a live process on this runtime.")
            return
    elif not previous_runtime_ended:
        return
    try:
        if lock.read_text(encoding="utf-8") == recorded_owner:
            lock.unlink(missing_ok=True)
            print("Cleared the stopped runtime's writer lock.", flush=True)
    except FileNotFoundError:
        pass


def wait_for_expired_writer(lock):
    try:
        recorded = read_json(lock)
        updated = lock.stat().st_mtime_ns
    except (FileNotFoundError, ValueError):
        return
    if not isinstance(recorded, dict) or recorded.get("lease_seconds") != LOCK_EXPIRY_SECONDS:
        return
    remaining = updated / 1e9 + LOCK_EXPIRY_SECONDS - time.time()
    if remaining > LOCK_EXPIRY_SECONDS:
        return
    if remaining > 0:
        print(f"Checking the previous writer for up to {int(remaining) + 1} seconds.", flush=True)
    while True:
        if remaining > 0:
            time.sleep(min(5, remaining))
        try:
            if read_json(lock) != recorded or lock.stat().st_mtime_ns != updated:
                return
            remaining = updated / 1e9 + LOCK_EXPIRY_SECONDS - time.time()
            if remaining <= 0:
                lock.unlink(missing_ok=True)
                print("Recovered an expired writer lock.", flush=True)
                return
        except (FileNotFoundError, ValueError):
            return


@contextmanager
def writer_lock(lock, *, previous_runtime_ended=False, wait_for_expiry=False):
    lock.parent.mkdir(parents=True, exist_ok=True)
    recover_run_lock(lock, previous_runtime_ended=previous_runtime_ended)
    if wait_for_expiry:
        wait_for_expired_writer(lock)
    try:
        fd = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError("This run has a writer lock. If the old runtime has stopped, check PREVIOUS_RUNTIME_ENDED and rerun.") from exc
    owner = {"host": platform.node(), "pid": os.getpid(), "started_utc": utc_stamp()}
    if wait_for_expiry:
        owner["lease_seconds"] = LOCK_EXPIRY_SECONDS
    stopped = threading.Event()
    lost = threading.Event()

    def ensure_writer():
        if lost.is_set() or not lock.is_file() or read_json(lock) != owner:
            raise RuntimeError("This runtime lost its writer lock. Restart to verify its saved progress.")

    def refresh():
        while not stopped.wait(LOCK_HEARTBEAT_SECONDS):
            try:
                with lock.open("r+", encoding="utf-8") as stream:
                    if json.load(stream) != owner:
                        lost.set()
                        return
                    # Whitespace keeps the owner record valid while refreshing its mtime.
                    stream.seek(0, os.SEEK_END)
                    stream.write("\n")
            except (OSError, ValueError, RuntimeError):
                lost.set()
                return

    heartbeat = None
    try:
        with fd:
            json.dump(owner, fd)
        if wait_for_expiry:
            heartbeat = threading.Thread(target=refresh, daemon=True)
            heartbeat.start()
        yield ensure_writer
    finally:
        stopped.set()
        if heartbeat is not None:
            heartbeat.join(timeout=1)
        try:
            owns_lock = read_json(lock) == owner
        except (FileNotFoundError, ValueError):
            owns_lock = False
        if owns_lock:
            lock.unlink(missing_ok=True)


def main():
    options = arguments()
    require_figure_font()
    started = time.monotonic()
    run = select_run(options)
    if options.run_id_file is not None:
        options.run_id_file.write_text(options.run_id, encoding="utf-8")
    print(f"Run directory: {run}", flush=True)
    with writer_lock(run / ".run.lock", previous_runtime_ended=options.recover_lock,
                     wait_for_expiry=options.wait_for_expired_lock) as ensure_writer:
        config = run_configuration(run, options)
        manifest_path = run / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {}
        complete = manifest.get("status") == "complete"
        if complete and artifact_hashes(run) != manifest["artifacts"]:
            print("The completed run has changed files. Verifying saved batches and rebuilding outputs.", flush=True)
            complete = False
        if not complete:
            environment = write_environment(run, config)
            print(f"GPU {environment['gpu']} · {config['precision']} · {environment['gpu_memory_gib']} GiB", flush=True)
            random.seed(config["seed"])
            np.random.seed(config["seed"])
            torch.manual_seed(config["seed"])
            manifest = work(run, config, options, started, ensure_writer)
        ensure_writer()
        destination = options.drive_root / "exports" / options.version / f"{options.run_id}-{manifest['status']}-{utc_stamp()}.zip"
        export_run(run, destination, manifest)
        print(f"Result ZIP: {destination}", flush=True)


if __name__ == "__main__":
    main()
