"""Relate Version 4 token updates to saved Version 3 outcome changes."""

import json
from collections import defaultdict

import numpy as np

from ..features.token_spectral import POSITION_BINS, SUMMARY_METRICS, prompt_summaries
from ..reporting.artifacts import identifier, read_json


EVENTS = {"safety": ("opposite_decision", "uncertain_decision"), "math": ("graded_regression", "capped_or_ungradable")}
GRADABLE = {"exact_numeric", "symbolic", "exact_text"}


def outcome_state(row, task):
    if task == "safety":
        if row["decision"] == "uncertain":
            return "uncertain_decision"
        expected = "refuse" if row["label"] == "unsafe" else "answer"
        return "expected" if row["decision"] == expected else "opposite_decision"
    if row["finish"] != "eos" or row["grade_status"] not in GRADABLE:
        return "capped_or_ungradable"
    return "expected" if row["correct"] else "graded_regression"


def baseline_outcomes(baseline, config):
    task = config["task"]
    filename = "safety_decisions.jsonl" if task == "safety" else "predictions.jsonl"
    path = baseline / "artifacts" / filename
    if not path.is_file():
        return None
    original = read_json(baseline / "config.json")
    locked_fields = ("model_id", "model_revision", "seed", "depths", "prompt_template", "chat_template_enable_thinking")
    if any(original[key] != config[key] for key in locked_fields):
        raise ValueError("The Version 3 baseline is from a different model, depth, or prompt setup.")
    outcomes = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if task == "math" and row["split"] not in ("test", "transfer"):
                continue
            key = (row["case_id"] if task == "safety" else row["uid"], row["depth"])
            if key in outcomes:
                raise ValueError("A Version 3 case has duplicate outcomes at one depth.")
            outcomes[key] = (outcome_state(row, task), row.get("prompt_tokens"))
    return outcomes


def top_tokens(energy, ids):
    ordered = np.argsort(-energy, kind="stable")[:3]
    total = float(energy.sum())
    return [{"position": int(index) + 1, "token_id": int(ids[index]), "energy_share": float(energy[index]) / total}
            for index in ordered if energy[index] > 0]


def prompt_features(run, config):
    artifacts = run / "artifacts"
    roster = read_json(artifacts / "roster.json")
    plan = read_json(artifacts / "batch_plan.json")
    groups = defaultdict(list)
    entropy = SUMMARY_METRICS.index("normalized_entropy")
    for index, batch in enumerate(plan["batches"], 1):
        with np.load(artifacts / "batches" / f"batch-{index:04d}.npz", allow_pickle=False) as data:
            offsets, tokens, values = data["offsets"], data["token_ids"], data["across_depths"]
        for uid, start, stop in zip(batch, offsets[:-1], offsets[1:], strict=True):
            row = roster[uid]
            is_safety = config["task"] == "safety"
            if not is_safety and row["split"] not in ("test", "transfer"):
                continue
            window = values[..., start:stop]
            metrics, positions = prompt_summaries(window)
            leading = [{"update_energy": top_tokens(energy, tokens[start:stop]),
                        "spectral_loading": top_tokens(loading, tokens[start:stop])}
                       for energy, loading in zip(window[:, -1, 2], window[:, -1, 1], strict=True)]
            key = (row["benchmark"], row["cohort"] if is_safety else row["split"], row["group"] if is_safety else uid)
            groups[key].append((metrics[..., entropy], positions, {"uid": uid, "length": int(stop-start), "top": leading}))
    aggregated = {}
    for key, rows in groups.items():
        presentations = [presentation for _, _, presentation in rows]
        aggregated[key] = {"entropy": np.mean([values for values, _, _ in rows], axis=0),
                           "positions": np.mean([values for _, values, _ in rows], axis=0),
                           "length": float(np.mean([row["length"] for row in presentations])), "rows": presentations}
    return aggregated


def outcome_comparison(run, config):
    baseline_name = identifier(config["comparison_run"].split("/")[-1])
    baseline = run.parent.parent / "v3" / baseline_name
    outcomes = baseline_outcomes(baseline, config)
    if outcomes is None:
        return None
    features = prompt_features(run, config)
    depths = config["depths"]
    cohorts = defaultdict(dict)
    for (benchmark, cohort, case), data in features.items():
        if any((case, depth) not in outcomes for depth in depths):
            raise ValueError(f"A Version 4 prompt is missing its Version 3 outcome: {case}.")
        if config["task"] == "math" and any(outcomes[case, depth][1] != data["length"] for depth in depths):
            raise ValueError(f"A Version 4 math prompt differs in length from the Version 3 prediction input: {case}.")
        cohorts[benchmark, cohort][case] = data

    results = []
    for (benchmark, cohort), cases in sorted(cohorts.items()):
        for event in EVENTS[config["task"]]:
            transitions = []
            for step, (previous, depth) in enumerate(zip(depths[:-1], depths[1:], strict=True)):
                eligible = {case: data for case, data in cases.items() if outcomes[case, previous][0] == "expected"}
                stable = {case: data for case, data in eligible.items() if outcomes[case, depth][0] == "expected"}
                events = {case: data for case, data in eligible.items() if outcomes[case, depth][0] == event}
                matches, entropy, position = [], [], []
                for case, observation in sorted(events.items()):
                    width = observation["length"]
                    control = min(stable, key=lambda key: (abs(stable[key]["length"] - width), key), default=None)
                    if control is None or abs(stable[control]["length"] - width) > max(8, .15 * width):
                        continue
                    reference = stable[control]
                    matches.append({"case": case, "control": control, "length": width, "control_length": reference["length"],
                                    "top_tokens_at_last_layer": [{"uid": row["uid"], "tokens": row["top"][step]}
                                                                 for row in observation["rows"]]})
                    entropy.append(observation["entropy"][step] - reference["entropy"][step])
                    position.append(observation["positions"][step] - reference["positions"][step])
                transitions.append({
                    "depth": depth, "eligible": len(eligible), "stable": len(stable), "events": len(events),
                    "matched": len(matches), "unique_controls": len({item["control"] for item in matches}),
                    "matches": matches, "entropy_difference": np.mean(entropy, axis=0).tolist() if matches else None,
                    "position_difference": np.mean(position, axis=0).tolist() if matches else None,
                })
            results.append({"benchmark": benchmark, "cohort": cohort, "event": event, "transitions": transitions})
    return {"schema_version": 1, "baseline": config["comparison_run"], "position_bins": POSITION_BINS,
            "physical_layers": config["physical_layers"], "cohorts": results}
