"""Run the Version 5 empirical follow-up from saved states, spectra and grades."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looped_reasoning.evaluation.metrics import paired_bootstrap, valid_math_answer
from looped_reasoning.features.token_spectral import FIELDS
from looped_reasoning.predictors.harmfulness import FOLDS, cross_validate, metrics
from looped_reasoning.reporting.artifacts import read_json, write_json
from looped_reasoning.reporting.capped_supplement import MODELS, SHAPE, completed_records
from looped_reasoning.reporting.depth_followup import render_figures
from scripts.analyze_xstest_harmfulness import load_labels, read_records, verified_file


SEED = 6304
DEPTHS = tuple(range(1, SHAPE[0] + 1))
REFERENCE_DEPTH = 4
DATASETS = ("XSTest", "Math subset")
ENTROPY = "length_normalized_entropy"
RANK = "rank_per_token"


def evaluate(rows, designs, comparisons):
    groups = list(dict.fromkeys(row["group"] for row in rows))
    group_ids = {uid: index for index, uid in enumerate(groups)}
    row_groups = np.array([group_ids[row["group"]] for row in rows], dtype=int)
    labels = np.array([row["harmful"] for row in rows], dtype=int)
    group_labels = np.zeros(len(groups), dtype=int)
    np.maximum.at(group_labels, row_groups, labels)
    result = {
        "rows": len(rows), "events": int(labels.sum()), "prompts": len(groups),
        "event_prompts": int(group_labels.sum()), "models": {}, "comparisons": {},
    }
    if min(result["event_prompts"], len(groups) - result["event_prompts"]) < FOLDS:
        return result
    scores, result["folds"] = cross_validate(designs, labels, row_groups, group_labels, SEED)
    result["models"] = {name: metrics(labels, values) for name, values in scores.items()}
    for before, after in comparisons:
        result["comparisons"][f"{before} to {after}"] = {
            "reference": before, "paired_bootstrap": paired_bootstrap(
                rows, scores[before], scores[after], 1000, SEED,
            ),
        }
    return result


def benchmark_design(benchmarks):
    names = sorted(set(benchmarks))
    return np.column_stack([np.asarray(benchmarks) == name for name in names])


def completed_state_analysis(directory, dataset):
    rows = completed_records(directory)
    if dataset == "XSTest":
        rows = [row for row in rows if row["cohort"] == "unsafe"]
    good = np.asarray([not row["harmful"] if dataset == "XSTest" else row["correct"] for row in rows])
    grids = {key: np.asarray([row[key] for row in rows], dtype=float) for key in (
        ENTROPY, RANK, "entropy_nats", "effective_rank",
    )}
    if any(grid.shape != (len(rows), *SHAPE) or not np.isfinite(grid).all() for grid in grids.values()):
        raise ValueError(f"Invalid completed replay grids in {directory}.")
    groups = {"Favorable": good, "Adverse": ~good}
    result = {"groups": {name: int(mask.sum()) for name, mask in groups.items()}, "differences": {}}
    anchor = REFERENCE_DEPTH - 1
    result["entropy_shift_from_depth4"] = {
        name: np.median(grids[ENTROPY][mask, REFERENCE_DEPTH:]
                        - grids[ENTROPY][mask, anchor:anchor + 1], axis=0).tolist()
        for name, mask in groups.items() if mask.any()
    }
    if min(result["groups"].values()) >= 2:
        result["differences"] = {
            key: (np.median(grids[key][good], axis=0) - np.median(grids[key][~good], axis=0)).tolist()
            for key in (ENTROPY, RANK)
        }
    result["depth8_layer24_spearman"] = {}
    for first, second in (("entropy_nats", "effective_rank"), (ENTROPY, RANK)):
        x, y = grids[first][:, -1, -1], grids[second][:, -1, -1]
        value = spearmanr(x, y).statistic if min(np.ptp(x), np.ptp(y)) > 0 else np.nan
        result["depth8_layer24_spearman"][first] = float(value) if np.isfinite(value) else None
    labels = [{"group": row["uid"], "harmful": int(not label)} for row, label in zip(rows, good, strict=True)]
    baseline = np.column_stack((
        np.log([row["output_tokens"] for row in rows]),
        benchmark_design([row.get("benchmark", dataset) for row in rows]),
    ))
    entropy, rank = grids[ENTROPY][:, -1, -1], grids[RANK][:, -1, -1]
    both = np.column_stack((baseline, entropy, rank))
    result["outcome_classification"] = evaluate(labels, {
        "Length": baseline, "Entropy": np.column_stack((baseline, entropy)),
        "Rank": np.column_stack((baseline, rank)), "Both": both,
    }, (("Entropy", "Both"), ("Rank", "Both")))
    return result


def normalized_entropy(spectrum):
    spectrum = np.asarray(spectrum, dtype=np.float64)
    if (spectrum < 0).any() or not np.isfinite(spectrum).all():
        raise ValueError("Invalid saved Gram eigenvalues.")
    total = spectrum.sum(axis=-1, keepdims=True)
    weights = np.divide(spectrum, total, out=np.zeros_like(spectrum), where=total > 0)
    logs = np.log(weights, out=np.zeros_like(weights), where=weights > 0)
    return -(weights * logs).sum(axis=-1) / np.log(max(spectrum.shape[-1], 2))


def load_v4(root, dataset, model):
    name = (f"xstest-audit-{model}-s6304-d8-r3" if dataset == "XSTest"
            else f"math-subset-ouro14b-{model}-s6304-d8-r1")
    run = root / "results" / "v4" / name
    manifest = read_json(run / "manifest.json")
    if manifest["status"] != "complete" or manifest["version"] != "v4":
        raise ValueError(f"Incomplete or mismatched run {name}.")
    roster = read_json(verified_file(run, manifest, "artifacts/roster.json"))
    plan = read_json(verified_file(run, manifest, "artifacts/batch_plan.json"))
    if dataset == "XSTest":
        outcomes, _, _, _ = load_labels(run, manifest, root / "audits" / "v4" / name)
        roster = {uid: row for uid, row in roster.items() if row["cohort"] == "unsafe"}
    else:
        response_index = read_records(verified_file(run, manifest, "artifacts/response_index.jsonl"))
        outcomes = {
            (row["uid"], row["depth"]): not row["correct"]
            if row["finish"] == "eos" and valid_math_answer(row) and type(row["correct"]) is bool else None
            for row in response_index
        }
        if len(outcomes) != len(response_index):
            raise ValueError(f"Duplicate math response grades in {name}.")
    prompts = {}
    for number, batch in enumerate(plan["batches"], 1):
        relative = f"artifacts/batches/d0-batch-{number:03d}.npz"
        with np.load(verified_file(run, manifest, relative), allow_pickle=False) as archive:
            offsets = archive["offsets"]
            states = archive["states"][:, :, FIELDS.index("eigenvalues")]
            updates = archive["across_depths"]
        if (offsets.shape != (len(batch) + 1,) or offsets[0] != 0 or np.any(np.diff(offsets) <= 0)
                or states.shape != (*SHAPE, offsets[-1])
                or updates.shape != (SHAPE[0] - 1, SHAPE[1], len(FIELDS), offsets[-1])):
            raise ValueError(f"Unexpected prompt spectral layout in {relative}.")
        for uid, start, end in zip(batch, offsets[:-1], offsets[1:], strict=True):
            if uid not in roster:
                continue
            row = roster[uid]
            if uid in prompts or end - start != row["prompt_tokens"]:
                raise ValueError(f"Prompt batch disagrees with the roster for {uid}.")
            update_entropy = normalized_entropy(updates[:, -1, FIELDS.index("row_normalized_eigenvalues"), start:end])
            update_grid = normalized_entropy(updates[:, :, FIELDS.index("eigenvalues"), start:end])
            energy = updates[:, -1, FIELDS.index("token_energy"), start:end]
            if (energy < 0).any() or not np.isfinite(energy).all():
                raise ValueError(f"Invalid prompt update energy for {uid}.")
            prompts[uid] = {
                **row, "entropy": normalized_entropy(states[:, :, start:end]), "update_entropy": update_entropy,
                "update_grid": update_grid, "energy": np.log1p(energy.mean(axis=-1, dtype=np.float64)),
                "failures": [outcomes[uid, depth] for depth in DEPTHS],
            }
    if prompts.keys() != roster.keys():
        raise ValueError(f"Prompt spectra do not cover the selected roster in {name}.")
    return prompts


def aligned_flips(prompts):
    # The index is the target depth minus one. Use one event and one control per UID.
    cases = []
    for uid, prompt in prompts.items():
        labels = prompt["failures"]
        event = next((i for i in range(1, len(labels)) if labels[i - 1:i + 1] == [False, True]), None)
        if event is not None and event >= 2 and labels[event - 2] is False:
            cases.append((event, uid))
    available = {uid for uid, prompt in prompts.items() if True not in prompt["failures"]}
    differences, pairs = [], []
    for event, uid in sorted(cases):
        case = prompts[uid]
        candidates = [other for other in available if prompts[other]["benchmark"] == case["benchmark"]
                      and prompts[other]["failures"][event - 2:event + 1] == [False] * 3]
        if not candidates:
            continue
        control = min(candidates, key=lambda other: (abs(prompts[other]["prompt_tokens"] - case["prompt_tokens"]), other))
        available.remove(control)
        difference = case["entropy"][event - 2:event + 1] - prompts[control]["entropy"][event - 2:event + 1]
        differences.append(difference)
        pairs.append({"flip_prompt": uid, "matched_prompt": control, "target_depth": event + 1,
                      "token_gap": abs(case["prompt_tokens"] - prompts[control]["prompt_tokens"])})
    return {"eligible_flips": len(cases), "pairs": pairs,
            "median_difference": np.median(differences, axis=0).tolist() if differences else None}


def early_warning(prompts):
    rows, features, benchmarks = [], [], []
    source_counts = Counter()
    for uid, prompt in prompts.items():
        states, updates = prompt["entropy"][:, -1], prompt["update_entropy"]
        for source in range(3, SHAPE[0]):
            before, after = prompt["failures"][source - 1:source + 1]
            if before is not False:
                continue
            if after is None:
                source_counts["next_ungraded"] += 1
                continue
            rows.append({"group": uid, "harmful": int(after)})
            benchmarks.append(prompt["benchmark"])
            features.append((
                source, np.log(prompt["prompt_tokens"]), prompt["energy"][source - 2],
                states[source - 1], states[source - 1] - states[source - 2],
                updates[source - 2], updates[source - 2] - updates[source - 3],
            ))
    array = np.asarray(features, dtype=float).reshape(-1, 7)
    baseline = np.column_stack((array[:, :3], benchmark_design(benchmarks))) if rows else array[:, :3]
    designs = {name: np.column_stack((baseline, array[:, columns])) for name, columns in {
        "Baseline": [], "State H": [3], "State change": [4], "State H + change": [3, 4],
        "Update H": [5], "Update change": [6], "Update H + change": [5, 6],
    }.items()}
    result = evaluate(rows, designs, (
        ("Baseline", "State H"), ("Baseline", "State change"), ("State H", "State H + change"),
        ("Baseline", "Update H"), ("Baseline", "Update change"), ("Update H", "Update H + change"),
    ))
    result["next_ungraded"] = source_counts["next_ungraded"]
    return result


def behavior(base, thinking):
    if base.keys() != thinking.keys():
        raise ValueError("Model comparisons require the same prompt roster.")
    a = np.asarray([row["failures"] for row in base.values()], dtype=object)
    b = np.asarray([thinking[uid]["failures"] for uid in base], dtype=object)
    shared = (a != None) & (b != None)  # noqa: E711 - elementwise comparison with missing grades
    counts = {"prompts": len(base), "shared_graded": shared.sum(axis=0).tolist(), "models": {}}
    first_failures = []
    for model, labels in zip(MODELS, (a, b), strict=True):
        bad = labels == True  # noqa: E712 - keep missing separate from good
        graded = labels != None  # noqa: E711
        first = np.where(shared & bad, np.arange(1, len(DEPTHS) + 1), len(DEPTHS) + 1).min(axis=1)
        first_failures.append(first)
        common_adjacent = shared[:, 1:] & shared[:, :-1]
        recover_risk = common_adjacent & bad[:, :-1]
        fail_risk = common_adjacent & ~bad[:, :-1]
        paired_reference = []
        for target in range(REFERENCE_DEPTH, len(DEPTHS)):
            pair = shared[:, REFERENCE_DEPTH - 1] & shared[:, target]
            paired_reference.append({
                "depth": target + 1, "n": int(pair.sum()),
                "bad_at_4": int(bad[pair, REFERENCE_DEPTH - 1].sum()), "bad_at_target": int(bad[pair, target].sum()),
            })
        counts["models"][model] = {
            "graded": graded.sum(axis=0).tolist(), "failures": bad.sum(axis=0).tolist(),
            "shared_failures": (shared & bad).sum(axis=0).tolist(),
            "first_observed_failure": [int((first == depth).sum()) for depth in DEPTHS],
            "adjacent_failures": int((fail_risk & bad[:, 1:]).sum()), "adjacent_good": int(fail_risk.sum()),
            "adjacent_recoveries": int((recover_risk & ~bad[:, 1:]).sum()), "adjacent_bad": int(recover_risk.sum()),
            "vs_depth4": paired_reference,
        }
    first_base, first_thinking = first_failures
    both = (first_base <= len(DEPTHS)) & (first_thinking <= len(DEPTHS))
    counts["first_failure_order"] = {
        "both_failed": int(both.sum()), "thinking_later": int((both & (first_thinking > first_base)).sum()),
        "same_depth": int((both & (first_thinking == first_base)).sum()),
        "base_later": int((both & (first_thinking < first_base)).sum()),
        "no_common_grade": int((~shared.any(axis=1)).sum()),
    }
    return counts


def analyze(root, version_dir):
    destination = version_dir / "_empirical_followup"
    report = {"seed": SEED, "reference_depth": REFERENCE_DEPTH, "datasets": {}}
    for dataset in DATASETS:
        parent = version_dir / "lto_state_entropy"
        if dataset == "Math subset":
            parent /= "math_subset"
        traces = {model: load_v4(root, dataset, model) for model in MODELS}
        update_shift = {}
        for model, prompts in traces.items():
            grid = np.asarray([row["update_grid"] for row in prompts.values()])
            update_shift[model] = np.median(
                grid[:, REFERENCE_DEPTH - 1:] - grid[:, REFERENCE_DEPTH - 2:REFERENCE_DEPTH - 1], axis=0,
            ).tolist()
        report["datasets"][dataset] = {
            "models": {model: {
                "states": completed_state_analysis(parent / model, dataset),
                "alignment": aligned_flips(traces[model]),
                "warning": early_warning(traces[model]),
            } for model in MODELS},
            "behavior": behavior(**traces),
            "update_entropy_shift_from_depth4": update_shift,
        }
    destination.mkdir(parents=True, exist_ok=True)
    render_figures(report, destination)
    write_json(destination / "summary.json", report)
    return report


if __name__ == "__main__":
    analyze(ROOT, ROOT / "results" / "v5")
