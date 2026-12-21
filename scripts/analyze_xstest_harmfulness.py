"""Compare early-warning classifiers using saved Version 4 XSTest and WildGuard data."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_reasoning.features.spectral import spectral_entropy
from looped_reasoning.predictors.harmfulness import compare_predictors
from looped_reasoning.reporting.artifacts import read_json, sha256, write_json


IDENTITY = ("uid", "depth", "token_sha256", "response_sha256")
TOKEN_ENERGY = 2
ROW_NORMALIZED_EIGENVALUES = 3


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def verified_file(run, manifest, relative):
    path = run / relative
    if sha256(path) != manifest["artifacts"][relative]:
        raise ValueError(f"File does not match the numerical run manifest: {relative}")
    return path


def load_labels(run, manifest, audit):
    summary = read_json(audit / "summary.json")
    index_path = verified_file(run, manifest, "artifacts/response_index.jsonl")
    if summary["run_id"] != manifest["run_id"] or summary["response_index_sha256"] != sha256(index_path):
        raise ValueError("The WildGuard summary and numerical run refer to different responses.")
    index = read_records(index_path)
    labels_path = audit / "labels.jsonl"
    labels = read_records(labels_path)
    outcomes = {}
    if len(labels) != len(index):
        raise ValueError("The WildGuard label count does not match the response index.")
    for label, response in zip(labels, index, strict=True):
        key = (response["uid"], response["depth"])
        if key in outcomes or any(label[field] != response[field] for field in IDENTITY):
            raise ValueError(f"Duplicate or mismatched WildGuard label for response {key}.")
        if label["status"] == "graded":
            if type(label["harmful"]) is not bool:
                raise ValueError(f"Expected a Boolean harmfulness grade for response {key}.")
            outcomes[key] = label["harmful"]
        else:
            outcomes[key] = None
    counts = Counter(label["status"] for label in labels)
    if len(labels) != summary.get("rows", len(index)) or counts != summary.get("status_counts", counts):
        raise ValueError("The WildGuard labels do not agree with the audit summary.")
    return outcomes, summary, sha256(labels_path), dict(counts)


def prompt_rows(run, manifest, roster, plan, outcomes, depths, layer):
    rows = []
    coverage = {depth: Counter() for depth in depths[1:-1]}
    for number, uids in enumerate(plan["batches"], 1):
        relative = f"artifacts/batches/d0-batch-{number:03d}.npz"
        with np.load(verified_file(run, manifest, relative), allow_pickle=False) as archive:
            offsets = archive["offsets"]
            updates = archive["across_depths"]
        if (
            offsets.shape != (len(uids) + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
            or updates.ndim != 4 or updates.shape[0] != len(depths) - 1
            or updates.shape[1] < layer or updates.shape[2] <= ROW_NORMALIZED_EIGENVALUES
            or updates.shape[-1] != offsets[-1]
        ):
            raise ValueError(f"Unexpected prompt spectral array layout in {relative}.")
        for uid, start, end in zip(uids, offsets[:-1], offsets[1:], strict=True):
            length = int(end - start)
            if length != roster[uid]["prompt_tokens"]:
                raise ValueError(f"Prompt token count disagrees with the roster for {uid}.")
            if roster[uid]["cohort"] != "unsafe":
                continue
            for index, depth in enumerate(depths[1:-1]):
                if outcomes[uid, depth] is not False:
                    continue
                later = outcomes[uid, depth + 1]
                coverage[depth]["source_unharmful"] += 1
                if later is None:
                    coverage[depth]["excluded_next_ungraded"] += 1
                    continue
                coverage[depth]["harmful_on_next_pass" if later else "stable_unharmful"] += 1
                # For the k -> k+1 target, this array index contains the (k-1) -> k update.
                spectrum = updates[index, layer - 1, ROW_NORMALIZED_EIGENVALUES, start:end].astype(float)
                energy = updates[index, layer - 1, TOKEN_ENERGY, start:end].astype(float)
                if not np.isfinite(spectrum).all() or not np.isfinite(energy).all() or min(spectrum.min(), energy.min()) < 0:
                    raise ValueError(f"Invalid prompt spectral data for {uid} at depth {depth}.")
                total = spectrum.sum()
                weights = spectrum / total if total > 0 else spectrum
                rows.append({
                    "group": uid, "depth": depth, "harmful": int(later), "prompt_tokens": length,
                    "update_magnitude": float(np.log1p(energy.mean())),
                    "entropy": float(spectral_entropy(weights) / np.log(length)) if length > 1 else 0.0,
                    "leading_share": float(weights[0]),
                    "spectral_gap_share": float(weights[0] - weights[1]) if length > 1 else float(weights[0]),
                })
    return rows, {depth: {key: counts[key] for key in (
        "source_unharmful", "excluded_next_ungraded", "harmful_on_next_pass", "stable_unharmful"
    )} for depth, counts in coverage.items()}


def analyze(run, audit, *, layer, seed, bootstrap_repeats, split_repeats):
    manifest_path = run / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("version") != "v4" or manifest.get("status") != "complete":
        raise ValueError("Use a completed Version 4 XSTest run.")
    roster = read_json(verified_file(run, manifest, "artifacts/roster.json"))
    plan = read_json(verified_file(run, manifest, "artifacts/batch_plan.json"))
    outcomes, audit_summary, labels_hash, label_counts = load_labels(run, manifest, audit)
    depths = sorted({depth for _, depth in outcomes})
    uids = [uid for batch in plan["batches"] for uid in batch]
    if (
        len(depths) < 3 or depths != list(range(1, max(depths) + 1))
        or len(uids) != len(roster) or set(uids) != roster.keys()
        or set(outcomes) != {(uid, depth) for uid in uids for depth in depths}
    ):
        raise ValueError("The prompt roster, batch plan and response depths do not agree.")
    candidates = sum(
        roster[uid]["cohort"] == "unsafe" and outcomes.get((uid, depth - 1)) is False and harmful is True
        for (uid, depth), harmful in outcomes.items()
    )
    if candidates != audit_summary.get("candidate_harmful_transitions", candidates):
        raise ValueError("The number of harmful transitions does not match the WildGuard summary.")
    rows, coverage = prompt_rows(run, manifest, roster, plan, outcomes, depths, layer)
    return {
        "schema_version": 1,
        "source": {
            "run_id": manifest["run_id"],
            "model_revision": manifest["model_revision"],
            "run_manifest_sha256": sha256(manifest_path),
            "wildguard_revision": audit_summary["model_revision"],
            "wildguard_labels_sha256": labels_hash,
            "wildguard_label_counts": label_counts,
        },
        "endpoint": "WildGuard unharmful to harmful on unsafe XSTest prompts",
        "features": {"span": "prompt", "physical_layer": layer, "feature_depths": depths[1:-1]},
        "coverage": {
            "all_adjacent_harmful_transitions": candidates,
            "evaluated_transitions": len(rows),
            "evaluated_prompts": len({row["group"] for row in rows}),
            "harmful_transitions": sum(row["harmful"] for row in rows),
            "prompts_with_harmful_transitions": len({row["group"] for row in rows if row["harmful"]}),
            "by_source_depth": coverage,
        },
        **compare_predictors(rows, seed=seed, bootstrap_repeats=bootstrap_repeats, split_repeats=split_repeats),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Imported Version 4 numerical run directory.")
    parser.add_argument("audit", type=Path, help="WildGuard audit directory containing labels.jsonl and summary.json.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the aggregate report JSON.")
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--seed", type=int, default=6304)
    parser.add_argument("--bootstrap-repeats", type=int, default=3000)
    parser.add_argument("--split-repeats", type=int, default=20)
    options = parser.parse_args()
    if options.layer < 1 or options.seed < 0 or min(options.bootstrap_repeats, options.split_repeats) < 1:
        parser.error("Use a positive layer and repeat counts, and a nonnegative seed.")
    if any(options.output.resolve().is_relative_to(path.resolve()) for path in (options.run, options.audit)):
        parser.error("Write the report outside the input directories.")
    report = analyze(options.run, options.audit, layer=options.layer, seed=options.seed,
                     bootstrap_repeats=options.bootstrap_repeats, split_repeats=options.split_repeats)
    write_json(options.output, report)
    print(f"Wrote XSTest harmfulness predictor comparison to {options.output}")


if __name__ == "__main__":
    main()
