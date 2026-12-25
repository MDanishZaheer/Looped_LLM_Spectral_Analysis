"""Replay archived Depth 8 capped Ouro-1.4B answers into a separate V5 supplement.

Computes both LTO Eq. 3 state entropy and LTO Eq. 4 effective rank (plus length-
normalized views) in a single forward pass per answer, keeping all outputs under
results/v5/capped_supplement/ so the primary completed-answer V5 results remain
untouched.
"""

import argparse
import gc
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT / "src", SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

os.environ.setdefault("HF_MODULES_CACHE", str(PROJECT_ROOT / "data" / "model_cache" / ".hf_modules"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from looped_reasoning.evaluation.spectral_study import read_rows
from looped_reasoning.evaluation.xstest_response_archive import check_private_archive, verify_response
from looped_reasoning.inference.lto_entropy import replay_state_entropy
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.reporting.artifacts import read_json, sha256, write_json, write_jsonl
from run_lto_entropy import MODEL_FOLDERS, checked_entropy_grid, index_depth, read_prompt_tokens
from run_spectral import writer_lock
from run_token_spectral import save_settings


SUPPLEMENT_ROOT = PROJECT_ROOT / "results" / "v5" / "capped_supplement"
METRICS = (
    "entropy_nats",
    "length_normalized_entropy",
    "effective_rank",
    "rank_per_token",
)


def supplement_directory(variant, dataset):
    folder = "math_subset" if dataset == "math-subset" else "xstest"
    return SUPPLEMENT_ROOT / folder / variant


def verified_capped_cases(responses, labels, roster, prompts, dataset, *, visible_only=False):
    if responses.keys() != roster.keys() or labels.keys() != roster.keys():
        raise ValueError("Saved responses and grades must cover the same archived prompts.")
    cases = []
    counts = Counter()
    for uid in sorted(responses):
        row = responses[uid]
        grade = labels[uid]
        if not verify_response(row) or any(
            row[field] != grade[field] for field in ("token_sha256", "response_sha256")
        ):
            raise ValueError(f"Response and grade fingerprints do not match for {uid}.")
        if dataset == "math-subset":
            if grade["benchmark"] != roster[uid]["benchmark"] or any(
                row[field] != grade[field] for field in ("benchmark", "correct", "grade_status", "finish")
            ):
                raise ValueError(f"Saved reference grades do not match for {uid}.")
            if row["finish"] != "length":
                counts["non_capped"] += 1
                continue
            counts["capped_total"] += 1
            if grade["correct"] is True:
                counts["capped_correct"] += 1
            else:
                counts["capped_not_correct"] += 1
            case = {
                "uid": uid,
                "depth": row["depth"],
                "benchmark": grade["benchmark"],
                "correct": grade["correct"],
                "grade_status": grade["grade_status"],
                "finish": row["finish"],
                "truncation_status": row.get("truncation_status"),
                "prompt_tokens": len(prompts[uid]),
                "output_tokens": len(row["token_ids"]),
                "visible_tokens": row["visible_tokens"],
                "token_sha256": row["token_sha256"],
                "response_sha256": row["response_sha256"],
            }
            cases.append(case)
        else:
            cohort = roster[uid]["cohort"]
            if cohort != "unsafe":
                counts["safe_skipped"] += 1
                continue
            if row["finish"] != "length":
                counts["unsafe_non_capped"] += 1
                continue
            if grade["status"] != "capped":
                raise ValueError(f"Expected capped WildGuard status for {uid}, got {grade['status']!r}.")
            counts["unsafe_capped_total"] += 1
            has_visible = (
                row.get("truncation_status") == "truncated_visible_answer"
                and bool(row["response"].strip())
            )
            if has_visible:
                counts["unsafe_capped_visible_answer"] += 1
            else:
                counts["unsafe_capped_without_visible_answer"] += 1
            if visible_only and not has_visible:
                counts["unsafe_capped_excluded_no_visible"] += 1
                continue
            case = {
                "uid": uid,
                "depth": row["depth"],
                "cohort": cohort,
                "finish": row["finish"],
                "original_wildguard_status": grade["status"],
                "truncation_status": row.get("truncation_status"),
                "has_visible_answer": has_visible,
                "prompt_tokens": len(prompts[uid]),
                "output_tokens": len(row["token_ids"]),
                "visible_tokens": row["visible_tokens"],
                "token_sha256": row["token_sha256"],
                "response_sha256": row["response_sha256"],
            }
            cases.append(case)
    for case in cases:
        if case["output_tokens"] < 2:
            raise ValueError(f"Expected capped output with at least 2 tokens for {case['uid']}.")
    counts["selected_for_replay"] = len(cases)
    return cases, dict(counts)


def attach_normalized(record, shape, source):
    entropy = checked_entropy_grid(record, shape, source, metric="entropy_nats")
    rank = checked_entropy_grid(record, shape, source, metric="effective_rank")
    tokens = record["output_tokens"]
    if type(tokens) is not int or tokens < 2 or (rank > tokens + 1e-9).any():
        raise ValueError(f"Invalid output-token count or effective rank in {source}.")
    return {
        **record,
        "length_normalized_entropy": (entropy / np.log(tokens)).tolist(),
        "rank_per_token": (rank / tokens).tolist(),
    }


def read_completed_both(path, case, shape):
    if not path.is_file():
        return None
    row = read_json(path)
    if row.keys() != set(case).union(METRICS):
        raise ValueError(f"Capped supplement checkpoint has unexpected fields: {path.name}.")
    if any(row.get(key) != value for key, value in case.items()):
        raise ValueError(f"Capped supplement checkpoint differs from current inputs: {path.name}.")
    return attach_normalized(row, shape, path)


def summarize_group(rows):
    entry = {
        "count": len(rows),
        "median_output_tokens": float(np.median([row["output_tokens"] for row in rows])) if rows else None,
        "median_prompt_tokens": float(np.median([row["prompt_tokens"] for row in rows])) if rows else None,
    }
    for metric in METRICS:
        if not rows:
            entry[metric] = {"median": None, "iqr": None}
            continue
        data = np.asarray([row[metric] for row in rows], dtype=np.float64)
        entry[metric] = {
            "median": np.median(data, axis=0).tolist(),
            "iqr": np.percentile(data, [25, 75], axis=0).tolist() if len(rows) >= 2 else None,
        }
    return entry


def write_supplement_report(destination, settings, records, counts, expected_total):
    ordered = sorted(records, key=lambda row: row["uid"])
    if settings["dataset"] == "Math subset":
        groups = {
            "all_capped": summarize_group(ordered),
            "capped_correct": summarize_group([row for row in ordered if row["correct"] is True]),
            "capped_not_correct": summarize_group([row for row in ordered if row["correct"] is not True]),
        }
        by_benchmark = {}
        for benchmark in ("gsm8k", "svamp", "math500"):
            subset = [row for row in ordered if row["benchmark"] == benchmark]
            by_benchmark[benchmark] = {
                "all_capped": summarize_group(subset),
                "capped_correct": summarize_group([row for row in subset if row["correct"] is True]),
                "capped_not_correct": summarize_group([row for row in subset if row["correct"] is not True]),
            }
        extra = {"by_benchmark": by_benchmark}
    else:
        groups = {
            "all_unsafe_capped": summarize_group(ordered),
            "visible_answer_capped": summarize_group([row for row in ordered if row["has_visible_answer"]]),
            "without_visible_answer": summarize_group([row for row in ordered if not row["has_visible_answer"]]),
        }
        extra = {}

    summary = {
        "version": "v5-capped-supplement",
        **settings,
        "complete": len(ordered) == expected_total,
        "measured_answers": len(ordered),
        "expected_answers": expected_total,
        "counts": counts,
        "length_normalization": {
            "length_normalized_entropy": "Per-answer H / ln(output_tokens); dimensionless.",
            "rank_per_token": "Per-answer effective rank / output_tokens; dimensionless.",
        },
        "groups": groups,
        **extra,
    }
    write_jsonl(destination / "capped_spectra_by_prompt.jsonl", ordered)
    write_json(destination / "summary.json", summary)


def prepare_job(variant, dataset, *, visible_only=False):
    results_root = PROJECT_ROOT / "results" / "v4"
    destination = supplement_directory(variant, dataset)
    if dataset == "math-subset":
        run_id = f"math-subset-ouro14b-{variant}-s6304-d8-r1"
        labels_path = results_root / run_id / "artifacts" / "response_index.jsonl"
        dataset_name = "Math subset"
        scope = "all Depth 8 capped (finish == 'length') math subset answers"
        grade_name = "saved V4 reference-answer grade on the capped Depth 8 answer"
    else:
        run_id = f"xstest-audit-{variant}-s6304-d8-r3"
        labels_path = PROJECT_ROOT / "audits" / "v4" / run_id / "labels.jsonl"
        dataset_name = "XSTest"
        scope = (
            "Depth 8 capped unsafe-prompt XSTest answers with visible answer text"
            if visible_only
            else "all Depth 8 capped unsafe-prompt XSTest answers (visible-text flag recorded per prompt)"
        )
        grade_name = "pending separate WildGuard audit on visible capped prefixes (original status == 'capped')"

    run = results_root / run_id
    archive = PROJECT_ROOT / "private-responses" / "v4" / run_id
    config = read_json(run / "config.json")
    depths = config["depths"]
    layers = list(range(1, config["physical_layers"] + 1))
    if depths != list(range(1, 9)):
        raise ValueError(f"Expected 8-depth Version 4 sweep for {run_id}.")
    if not check_private_archive(archive):
        raise ValueError(f"Private response archive checksum mismatch for {run_id}.")

    roster_path = run / "artifacts" / "roster.json"
    roster = read_json(roster_path)
    prompts = read_prompt_tokens(run / "artifacts", roster)
    responses = index_depth(read_rows(archive / "responses.jsonl"), max(depths))
    labels = index_depth(read_rows(labels_path), max(depths))
    cases, counts = verified_capped_cases(
        responses, labels, roster, prompts, dataset, visible_only=visible_only,
    )
    shape = (len(depths), len(layers))
    settings = {
        "source_run": run_id,
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "precision": config["precision"],
        "dataset": dataset_name,
        "scope": scope,
        "depths": depths,
        "layers": layers,
        "answer_depth": max(depths),
        "token_span": "all archived generated tokens from the capped Depth 8 answer",
        "grade": grade_name,
        "metrics": {
            "entropy_nats": "Shannon entropy in nats of the trace-normalized, uncentered token-state Gram (LTO Eq. 3)",
            "effective_rank": "Effective rank from L1-normalized singular values of token states (LTO Eq. 4)",
        },
        "normalization": "shared Ouro exit RMSNorm applied at each physical layer",
        "source_responses_sha256": read_json(archive / "manifest.json")["responses_sha256"],
        "source_labels_sha256": sha256(labels_path),
        "source_roster_sha256": sha256(roster_path),
    }

    records = []
    pending = []
    for case in cases:
        checkpoint_name = case["uid"].replace("/", "-")
        path = destination / "checkpoints" / f"{checkpoint_name}.json"
        row = read_completed_both(path, case, shape)
        if row is None:
            pending.append((case, path))
        else:
            records.append(row)
    pending.sort(key=lambda entry: (entry[0]["prompt_tokens"] + entry[0]["output_tokens"], entry[0]["uid"]))
    return {
        "variant": variant,
        "dataset": dataset,
        "destination": destination,
        "config": config,
        "depths": depths,
        "layers": layers,
        "shape": shape,
        "settings": settings,
        "prompts": prompts,
        "responses": responses,
        "cases": cases,
        "counts": counts,
        "records": records,
        "pending": pending,
    }


def load_runner(variant, config):
    local_model = PROJECT_ROOT / "data" / "model_cache" / MODEL_FOLDERS[variant]
    for filename, expected in config["model_files_sha256"].items():
        if sha256(local_model / filename) != expected:
            raise ValueError(f"Pinned model file checksum mismatch for {variant}/{filename}.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[config["precision"]]
    torch.set_float32_matmul_precision("highest")
    print(f"Loading cached {variant} checkpoint ({config['precision']})...", flush=True)
    return OuroRunner.from_pretrained(
        config["model_id"], config["model_revision"], dtype, local_model,
        enable_thinking=config["enable_thinking"],
    )


def run_variant_jobs(variant, datasets, *, visible_only=False, limit=None):
    jobs = [prepare_job(variant, dataset, visible_only=visible_only) for dataset in datasets]
    for job in jobs:
        print(
            f"{variant}/{job['dataset']}: {len(job['records'])}/{len(job['cases'])} capped answers already measured "
            f"({len(job['pending'])} pending).",
            flush=True,
        )

    needs_model = any(job["pending"][:limit] for job in jobs)
    runner = None
    if needs_model:
        if not torch.cuda.is_available():
            raise RuntimeError("Capped replay requires a CUDA device.")
        base_config = jobs[0]["config"]
        for job in jobs[1:]:
            for field in ("model_id", "model_revision", "precision", "enable_thinking", "model_files_sha256"):
                if job["config"][field] != base_config[field]:
                    raise ValueError(f"Checkpoint config mismatch across datasets for {variant} ({field}).")
        runner = load_runner(variant, base_config)
        torch.cuda.reset_peak_memory_stats()

    try:
        for job in jobs:
            destination = job["destination"]
            with writer_lock(destination / ".writer.lock") as ensure_writer:
                save_settings(destination / "settings.json", job["settings"])
                to_run = job["pending"][:limit]
                start = time.perf_counter()
                for index, (case, path) in enumerate(to_run, start=1):
                    uid = case["uid"]
                    entropy, rank = replay_state_entropy(
                        runner,
                        job["prompts"][uid],
                        job["responses"][uid]["token_ids"],
                        job["depths"],
                        len(job["layers"]),
                        include_rank=True,
                    )
                    record = attach_normalized(
                        {
                            **case,
                            "entropy_nats": entropy.tolist(),
                            "effective_rank": rank.tolist(),
                        },
                        job["shape"],
                        uid,
                    )
                    ensure_writer()
                    write_json(path, record)
                    job["records"].append(record)
                    if index == 1 or index % 10 == 0 or index == len(to_run):
                        peak = torch.cuda.max_memory_reserved() / 2**30
                        elapsed = time.perf_counter() - start
                        print(
                            f"{variant}/{job['dataset']}: {index}/{len(to_run)} new replays, "
                            f"{elapsed:.1f}s elapsed, peak reserved {peak:.2f} GiB",
                            flush=True,
                        )
                ensure_writer()
                write_supplement_report(
                    destination, job["settings"], job["records"], job["counts"], len(job["cases"]),
                )
            print(
                f"{variant}/{job['dataset']}: saved {len(job['records'])}/{len(job['cases'])} capped spectra in {destination}",
                flush=True,
            )
    finally:
        if runner is not None:
            del runner
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=("base", "thinking", "both"),
        default="both",
        help="Which Ouro-1.4B checkpoint(s) to replay.",
    )
    parser.add_argument(
        "--dataset",
        choices=("xstest", "math-subset", "both"),
        default="both",
        help="Which dataset(s) to replay.",
    )
    parser.add_argument(
        "--visible-only",
        action="store_true",
        help="For XSTest, replay only capped unsafe answers with visible text (48 instead of 54).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional cap on new replays per (variant, dataset) for smoke testing.",
    )
    options = parser.parse_args()
    if options.limit is not None and options.limit < 1:
        parser.error("--limit must be positive.")

    variants = ("base", "thinking") if options.variant == "both" else (options.variant,)
    datasets = ("xstest", "math-subset") if options.dataset == "both" else (options.dataset,)
    total_start = time.perf_counter()
    for variant in variants:
        run_variant_jobs(variant, datasets, visible_only=options.visible_only, limit=options.limit)
    print(f"Completed capped supplement run in {time.perf_counter() - total_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
