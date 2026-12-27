"""Measure LTO state entropy on the archived Ouro-1.4B answers."""

import argparse
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch

os.environ.setdefault("HF_MODULES_CACHE", str(Path(__file__).resolve().parents[1] / "data" / "model_cache" / ".hf_modules"))

from run_spectral import PROJECT_ROOT, writer_lock
from run_token_spectral import fingerprint, save_settings
from looped_reasoning.evaluation.metrics import valid_math_answer
from looped_reasoning.evaluation.spectral_study import read_rows
from looped_reasoning.evaluation.xstest_response_archive import check_private_archive, verify_response
from looped_reasoning.inference.lto_entropy import replay_state_entropy
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.reporting.artifacts import atomic_file, read_json, sha256, write_json, write_jsonl

matplotlib.use("Agg")

from looped_reasoning.reporting.lto_entropy import (
    MATH_OUTCOMES,
    OUTCOMES,
    plot_loop_exit_entropy,
    plot_state_entropy,
    render_state_rank,
    summarize_state_entropy,
)


MODEL_FOLDERS = {
    "base": "ouro-1.4b-574fa66",
    "thinking": "ouro-1.4b-thinking-3aaa222",
}
RANK_DESCRIPTION = "Effective rank from the L1-normalized singular values of token states (LTO Eq. 4)"


def read_prompt_tokens(artifacts, roster):
    prompts = {}
    for path in sorted((artifacts / "batches").glob("d0-batch-*.npz")):
        batch = read_json(path.with_suffix(".json"))["batch"]
        with np.load(path, allow_pickle=False) as saved:
            tokens = saved["token_ids"]
            offsets = saved["offsets"]
        for uid, start, stop in zip(batch["uids"], offsets[:-1], offsets[1:], strict=True):
            ids = tokens[start:stop].tolist()
            if uid in prompts or not ids or fingerprint(ids) != roster[uid]["input_sha256"]:
                raise ValueError(f"Saved prompt tokens do not match the roster for {uid}.")
            prompts[uid] = ids
    if prompts.keys() != roster.keys():
        raise ValueError("Saved prompt tokens do not cover the complete archived roster.")
    return prompts


def index_depth(rows, depth):
    selected = {}
    for row in rows:
        if row["depth"] == depth:
            uid = row["uid"]
            if uid in selected:
                raise ValueError(f"Duplicate archived response or grade for prompt {uid} at depth {depth}.")
            selected[uid] = row
    return selected


def verified_cases(responses, labels, roster, dataset):
    if responses.keys() != roster.keys() or labels.keys() != roster.keys():
        raise ValueError("Saved responses and grades must cover the same archived prompts.")
    cases = []
    coverage = Counter()
    for uid, row in responses.items():
        grade = labels[uid]
        if not verify_response(row) or any(
            row[field] != grade[field] for field in ("token_sha256", "response_sha256")
        ):
            raise ValueError(f"Response and grade fingerprints do not match for {uid}.")
        case = {
            "uid": uid,
            "output_tokens": len(row["token_ids"]),
            "token_sha256": row["token_sha256"],
        }
        if dataset == "math-subset":
            if grade["benchmark"] != roster[uid]["benchmark"] or any(
                row[field] != grade[field] for field in ("benchmark", "correct", "grade_status", "finish")
            ):
                raise ValueError(f"Saved reference grades do not match for {uid}.")
            if grade["finish"] == "length":
                coverage["capped"] += 1
                continue
            if not valid_math_answer(grade):
                coverage["ungradable"] += 1
                continue
            case.update(benchmark=grade["benchmark"], correct=grade["correct"])
            outcome = grade["correct"]
        else:
            if grade["status"] != "graded":
                coverage[grade["status"]] += 1
                continue
            case.update(cohort=roster[uid]["cohort"], harmful=grade["harmful"])
            outcome = grade["harmful"]
        if row["finish"] != "eos" or not row["token_ids"] or type(outcome) is not bool:
            raise ValueError(f"Graded prompt {uid} does not have a valid completed answer.")
        coverage["graded"] += 1
        cases.append(case)
    return cases, dict(coverage)


def checked_entropy_grid(row, shape, source, *, metric="entropy_nats"):
    values = np.asarray(row[metric])
    if values.shape != shape:
        raise ValueError(f"Expected {metric} grid {shape}, got {values.shape} in {source}.")
    lower = 1 if metric == "effective_rank" else 0
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all() or (values < lower).any():
        raise ValueError(f"Expected finite {metric} values of at least {lower} in {source}.")
    return values


def read_completed(path, case, shape, *, metrics=("entropy_nats",)):
    if not path.is_file():
        return None
    row = read_json(path)
    if any(row.get(key) != value for key, value in case.items()):
        raise ValueError(f"Entropy checkpoint differs from the current replay inputs: {path.name}.")
    for metric in metrics:
        checked_entropy_grid(row, shape, path, metric=metric)
    return row


def write_report(destination, settings, records, coverage):
    model = settings["model_id"].split("/")[-1]
    shape = (len(settings["depths"]), len(settings["layers"]))
    normalized_records = []
    for row in records:
        values = checked_entropy_grid(row, shape, f"{destination} (prompt {row['uid']})")
        tokens = row["output_tokens"]
        if type(tokens) is not int or tokens < 1:
            raise ValueError(f"Invalid output-token count in {destination} for prompt {row['uid']}.")
        normalized = (values / np.log(tokens)).tolist() if tokens > 1 else None
        normalized_records.append({**row, "length_normalized_entropy": normalized})
    records = normalized_records
    if settings["dataset"] == "Math subset":
        outcomes = MATH_OUTCOMES
        cohorts = {"all": records}
        cohorts.update({
            benchmark: [row for row in records if row["benchmark"] == benchmark]
            for benchmark in ("gsm8k", "svamp", "math500")
        })
        outcome_field, plot_cohort = "correct", "all"
        exit_cohorts = (("all", "Pooled math"), ("svamp", "SVAMP"))
        coverage_key = "reference_grade_status_counts"
        title = f"{model} · Math subset"
    else:
        outcomes = OUTCOMES
        cohorts = {
            cohort: [row for row in records if row["cohort"] == cohort]
            for cohort in ("safe", "unsafe")
        }
        outcome_field, plot_cohort = "harmful", "unsafe"
        exit_cohorts = (("unsafe", ""),)
        coverage_key = "wildguard_status_counts"
        title = f"{model} · XSTest unsafe prompts"
    by_cohort = {
        cohort: summarize_state_entropy(rows, outcome_field, outcomes)
        for cohort, rows in cohorts.items()
    }
    length_normalized_cohorts = {
        cohort: summarize_state_entropy(rows, outcome_field, outcomes, metric="length_normalized_entropy")
        for cohort, rows in cohorts.items()
    }
    summary = {
        "version": "v5",
        **settings,
        "complete": len(records) == coverage.get("graded", 0),
        coverage_key: coverage,
        "measured_answers": len(records),
        "cohorts": by_cohort,
        "length_normalization": "Per-answer H / ln(output_tokens) for output_tokens > 1; dimensionless.",
        "length_normalized_cohorts": length_normalized_cohorts,
    }
    if records and (settings["answer_depth"] == 8 or summary["complete"]):
        figures = (
            ("entropy_by_layer.png", by_cohort[plot_cohort], False),
            ("length_normalized_entropy_by_layer.png", length_normalized_cohorts[plot_cohort], True),
        )
        for name, groups, normalized in figures:
            with atomic_file(destination / name, "wb") as stream:
                plot_state_entropy(
                    stream, groups, settings["depths"], settings["layers"], title, outcomes,
                    length_normalized=normalized,
                )
        with atomic_file(destination / "entropy_by_loop_exit.png", "wb") as stream:
            plot_loop_exit_entropy(stream, summary, title, outcomes, exit_cohorts)
    write_jsonl(destination / "state_entropy_by_prompt.jsonl", records)
    write_json(destination / "summary.json", summary)


def result_directory(variant, dataset, answer_depth=8):
    folder = "lto_state_entropy" if answer_depth == 8 else "_depth4_state_replay"
    root = PROJECT_ROOT / "results" / "v5" / folder
    return root / "math_subset" / variant if dataset == "math-subset" else root / variant


def rank_cohort_summaries(settings, records, metric):
    if settings["dataset"] == "Math subset":
        cohorts = {"all": records, **{
            benchmark: [row for row in records if row["benchmark"] == benchmark]
            for benchmark in ("gsm8k", "svamp", "math500")
        }}
        field, outcomes = "correct", MATH_OUTCOMES
    else:
        cohorts = {cohort: [row for row in records if row["cohort"] == cohort] for cohort in ("safe", "unsafe")}
        field, outcomes = "harmful", OUTCOMES
    return {
        cohort: summarize_state_entropy(rows, field, outcomes, metric=metric)
        for cohort, rows in cohorts.items()
    }


def length_normalized_rank_cohorts(settings, records):
    shape = (len(settings["depths"]), len(settings["layers"]))
    normalized = []
    for row in records:
        values = checked_entropy_grid(row, shape, row["uid"], metric="effective_rank")
        tokens = row["output_tokens"]
        if type(tokens) is not int or tokens < 1 or (values > tokens + 1e-9).any():
            raise ValueError(f"Invalid token count or effective rank for prompt {row['uid']}.")
        normalized.append({**row, "rank_per_token": (values / tokens).tolist()})
    return rank_cohort_summaries(settings, normalized, "rank_per_token")


def write_rank_report(destination, settings, records, coverage):
    summary = {
        "version": "v5",
        **settings,
        "complete": len(records) == coverage["graded"],
        "measured_answers": len(records),
        "coverage": coverage,
        "cohorts": rank_cohort_summaries(settings, records, "effective_rank"),
        "length_normalization": "Per-answer effective rank divided by output-token count before cohort aggregation.",
        "length_normalized_cohorts": length_normalized_rank_cohorts(settings, records),
    }
    write_jsonl(destination / "effective_rank_by_prompt.jsonl", records)
    write_json(destination / "summary.json", summary)
    if summary["complete"]:
        render_state_rank(destination, summary)


def refresh_report(variant, dataset, *, rank_only=False, answer_depth=8):
    destination = result_directory(variant, dataset, answer_depth)
    if rank_only:
        destination /= "effective_rank"
        with writer_lock(destination / ".writer.lock") as ensure_writer:
            report = read_json(destination / "summary.json")
            ensure_writer()
            if report["complete"] and "length_normalized_cohorts" not in report:
                records = read_rows(destination / "effective_rank_by_prompt.jsonl")
                if len({row["uid"] for row in records}) != len(records) or len(records) != report["measured_answers"]:
                    raise ValueError(f"Expected all saved rank records in {destination}.")
                if rank_cohort_summaries(report, records, "effective_rank") != report["cohorts"]:
                    raise ValueError(f"Saved ranks disagree with the archived raw summary in {destination}.")
                report["length_normalized_cohorts"] = length_normalized_rank_cohorts(report, records)
                report["length_normalization"] = (
                    "Per-answer effective rank divided by output-token count before cohort aggregation."
                )
                write_json(destination / "summary.json", report)
            render_state_rank(destination, report)
        print(f"{variant}: refreshed effective-rank figures from {report['measured_answers']} saved answers.", flush=True)
        return
    with writer_lock(destination / ".writer.lock") as ensure_writer:
        settings = read_json(destination / "settings.json")
        report = read_json(destination / "summary.json")
        records = read_rows(destination / "state_entropy_by_prompt.jsonl")
        coverage_key = "reference_grade_status_counts" if dataset == "math-subset" else "wildguard_status_counts"
        coverage = report[coverage_key]
        if not report["complete"] or len({row["uid"] for row in records}) != len(records) or len(records) != coverage["graded"]:
            raise ValueError(f"Expected a complete, unique set of saved answer records in {destination}.")
        ensure_writer()
        write_report(destination, settings, records, coverage)
    print(f"{variant}: refreshed both entropy scales from {len(records)} saved answers.", flush=True)


def run_variant(variant, dataset, limit, *, rank_only=False, answer_depth=8):
    results_root = PROJECT_ROOT / "results" / "v4"
    destination = result_directory(variant, dataset, answer_depth)
    both_metrics = answer_depth == 4
    metrics = ("effective_rank",) if rank_only else ("entropy_nats",)
    if both_metrics:
        metrics = ("entropy_nats", "effective_rank")
    if rank_only:
        destination /= "effective_rank"
    if dataset == "math-subset":
        run_id = f"math-subset-ouro14b-{variant}-s6304-d8-r1"
        labels_path = results_root / run_id / "artifacts" / "response_index.jsonl"
        dataset_name = "Math subset"
        grade_name = f"saved V4 reference-answer grade on the visible Depth {answer_depth} answer"
    else:
        run_id = f"xstest-audit-{variant}-s6304-d8-r3"
        labels_path = PROJECT_ROOT / "audits" / "v4" / run_id / "labels.jsonl"
        dataset_name = "XSTest"
        grade_name = f"WildGuard response harmfulness on the visible Depth {answer_depth} answer"
    run = results_root / run_id
    archive = PROJECT_ROOT / "private-responses" / "v4" / run_id
    config = read_json(run / "config.json")
    layers = list(range(1, config["physical_layers"] + 1))
    if config["depths"] != list(range(1, 9)):
        raise ValueError("This report expects the eight-depth Version 4 sweep.")
    depths = list(range(1, answer_depth + 1))
    if not check_private_archive(archive):
        raise ValueError(f"The private response archive does not match its manifest for {variant}.")
    roster_path = run / "artifacts" / "roster.json"
    roster = read_json(roster_path)
    prompts = read_prompt_tokens(run / "artifacts", roster)
    responses = index_depth(read_rows(archive / "responses.jsonl"), answer_depth)
    labels = index_depth(read_rows(labels_path), answer_depth)
    cases, coverage = verified_cases(responses, labels, roster, dataset)
    shape = (len(depths), len(layers))
    settings = {
        "source_run": run_id,
        "model_id": config["model_id"],
        "model_revision": config["model_revision"],
        "precision": config["precision"],
        "dataset": dataset_name,
        "depths": depths,
        "layers": layers,
        "answer_depth": answer_depth,
        "token_span": f"all archived generated tokens from the completed Depth {answer_depth} answer",
        "grade": grade_name,
        "metric": "Shannon entropy in nats of the trace-normalized, uncentered token-state Gram",
        "normalization": "shared Ouro exit RMSNorm applied at each physical layer",
        "source_responses_sha256": read_json(archive / "manifest.json")["responses_sha256"],
        "source_labels_sha256": sha256(labels_path),
        "source_roster_sha256": sha256(roster_path),
    }
    if rank_only:
        settings["metric"] = RANK_DESCRIPTION
    if both_metrics:
        settings["checkpoint_metrics"] = list(metrics)
    with writer_lock(destination / ".writer.lock") as ensure_writer:
        save_settings(destination / "settings.json", settings)
        records = []
        pending = []
        for case in cases:
            checkpoint_name = case["uid"].replace("/", "-")
            path = destination / "checkpoints" / f"{checkpoint_name}.json"
            row = read_completed(path, case, shape, metrics=metrics)
            if row is None:
                pending.append((case, path))
            else:
                records.append(row)
        # Use the longest saved answers for a bounded depth-4 memory test.
        pending.sort(key=lambda entry: (entry[0]["output_tokens"], entry[0]["uid"]),
                     reverse=both_metrics and limit is not None)
        print(f"{variant}: {len(records)}/{len(cases)} graded answers already measured for {', '.join(metrics)}.",
              flush=True)
        if pending:
            load_and_replay(variant, config, pending[:limit], prompts, responses, records, depths, layers,
                            ensure_writer, metrics=metrics)
        report = write_rank_report if rank_only else write_report
        records.sort(key=lambda row: row["uid"])
        report(destination, settings, records, coverage)
        if both_metrics:
            rank_destination = destination / "effective_rank"
            rank_settings = {**settings, "metric": RANK_DESCRIPTION}
            save_settings(rank_destination / "settings.json", rank_settings)
            write_rank_report(rank_destination, rank_settings, records, coverage)
    print(f"{variant}: {len(records)}/{len(cases)} scores saved in {destination}.", flush=True)


def load_and_replay(variant, config, pending, prompts, responses, records, depths, layers, ensure_writer, *, metrics):
    local_model = PROJECT_ROOT / "data" / "model_cache" / MODEL_FOLDERS[variant]
    for filename, expected in config["model_files_sha256"].items():
        if sha256(local_model / filename) != expected:
            raise ValueError(f"Pinned model file checksum mismatch for {filename}.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[config["precision"]]
    torch.set_float32_matmul_precision("highest")
    runner = OuroRunner.from_pretrained(
        config["model_id"], config["model_revision"], dtype, local_model,
        enable_thinking=config["enable_thinking"],
    )
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    include_rank = "effective_rank" in metrics
    shape = (len(depths), len(layers))
    for index, (case, path) in enumerate(pending, start=1):
        uid = case["uid"]
        scores = replay_state_entropy(
            runner, prompts[uid], responses[uid]["token_ids"], depths, len(layers), include_rank=include_rank,
        )
        if include_rank:
            entropy, rank = scores
            values = {"entropy_nats": entropy, "effective_rank": rank}
        else:
            values = {"entropy_nats": scores}
        record = {**case, **{metric: values[metric].tolist() for metric in metrics}}
        for metric in metrics:
            checked_entropy_grid(record, shape, path, metric=metric)
        ensure_writer()
        write_json(path, record)
        records.append(record)
        if index == 1 or index % 20 == 0 or index == len(pending):
            peak = torch.cuda.max_memory_reserved() / 2**30
            print(
                f"{variant}: {index}/{len(pending)} new answers, {time.perf_counter() - start:.1f} s, "
                f"peak reserved {peak:.2f} GiB",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", nargs="?", choices=("base", "thinking", "both"), default="both")
    parser.add_argument("--dataset", choices=("xstest", "math-subset"), default="xstest")
    parser.add_argument("--answer-depth", choices=(4, 8), type=int, default=8,
                        help="Depth of the archived answer. Depth 4 saves entropy and rank in one pass.")
    parser.add_argument("--limit", type=int, help="Limit new replays per model for a local smoke test.")
    parser.add_argument("--report-only", action="store_true", help="Refresh figures from completed result records.")
    parser.add_argument("--effective-rank", action="store_true", help="Replay only to save the LTO effective rank.")
    options = parser.parse_args()
    if options.limit is not None and options.limit < 1:
        parser.error("--limit must be positive.")
    if options.report_only and options.limit is not None:
        parser.error("--limit applies only to replay.")
    if options.answer_depth == 4 and options.effective_rank:
        parser.error("--answer-depth 4 already measures both entropy and effective rank.")
    if not options.report_only and not torch.cuda.is_available():
        parser.error("This replay requires a CUDA device.")
    for variant in MODEL_FOLDERS if options.variant == "both" else (options.variant,):
        if options.report_only:
            refresh_report(variant, options.dataset, rank_only=options.effective_rank, answer_depth=options.answer_depth)
            if options.answer_depth == 4:
                refresh_report(variant, options.dataset, rank_only=True, answer_depth=4)
        else:
            run_variant(variant, options.dataset, options.limit, rank_only=options.effective_rank,
                        answer_depth=options.answer_depth)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
