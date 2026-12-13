"""Replay run checkpoints for Version 3 without model inference."""

import json
from collections import defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from ..data.safety import LABEL_ORDERS
from ..features.representations import representation_report, trajectory_geometry
from ..features.spectral import layer_update_gram
from ..predictors.layer_transitions import evaluate_layers, transition_rows, xstest_split
from ..reporting.artifacts import atomic_file, read_json, write_json, write_jsonl
from ..reporting.spectral_study import save_study_figures
from .layer_readouts import spectral_profiles


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def checkpoint_records(artifacts, config):
    safety = config["task"] == "safety"
    roster = {row["uid"]: row for row in read_rows(artifacts / "questions.jsonl")}
    batches = read_json(artifacts / "batch_plan.json")["batches"]
    for index, batch_ids in enumerate(batches):
        with np.load(artifacts / "traces" / f"batch-{index:05}.npz", allow_pickle=False) as trace:
            payload = json.loads(trace["payload"].item())
            if payload["ids"] != batch_ids:
                raise ValueError(f"Batch {index} has different IDs from the saved plan.")
            states = trace["states"]
            samples = dict(zip(trace["sampled_layer_indices"], trace["sampled_layer_states"], strict=True))
            highest = trace["highest_layer_states"] if "highest_layer_states" in trace.files else [None] * len(batch_ids)
            key = "readout_depth_gram" if safety else "prompt_depth_gram"
            grams = trace[key] if key in trace.files else [None] * len(batch_ids)
            key = "readout_layer_gram" if safety else "prompt_layer_gram"
            layer_grams = trace[key] if key in trace.files else [None] * len(batch_ids)
            full = trace["full_layer_states"] if "full_layer_states" in trace.files else [None] * len(batch_ids)
            scores = trace["readout_score"] if safety else [None] * len(batch_ids)
            for i, uid in enumerate(batch_ids):
                row = roster[uid]
                if safety:
                    row = {**row, "split": xstest_split(row["case_id"], config["seed"]), "benchmark": "xstest"}
                yield {**row, "states": states[i], "highest": highest[i], "sampled": samples.get(i),
                       "gram": grams[i], "layer_gram": layer_grams[i], "full": full[i],
                       "score": scores[i], "observations": payload["predictions"][i]}


def observed_update_spectra(records, config):
    safety = config["task"] == "safety"
    grouped = defaultdict(lambda: defaultdict(list))
    for row in records:
        if safety:
            grouped[f"xstest/{row['label']}"][row["case_id"]].append(row)
        else:
            grouped[f"{row['benchmark']}/{row['split']}"][row["uid"]].append(row)
    report = {"context": "xstest_probe_prompt" if safety else "original_generation_prompt", "cohorts": {}}
    for key, by_prompt in sorted(grouped.items()):
        prompts = list(by_prompt.values())
        expected_orders = 2 if safety else 1
        if any(len(prompt) != expected_orders for prompt in prompts):
            raise ValueError(f"Unexpected number of prompt presentations in {key}.")
        cohort = {"n_prompts": len(prompts)}
        for axis, field in (("within_pass", "layer_gram"), ("across_pass", "gram")):
            if all(row[field] is not None for prompt in prompts for row in prompt):
                gram = np.asarray([[row[field] for row in prompt] for prompt in prompts])
                cohort[axis] = spectral_profiles(gram, None, config["window"], include_single=True)
        report["cohorts"][key] = cohort
    return report


def label_distribution_statistics(margins):
    # The two normalized label logits are determined by their signed difference.
    log_probs = np.stack((-np.logaddexp(0, -margins), -np.logaddexp(0, margins)), axis=-1)
    probs = np.exp(log_probs)
    log_mix = np.logaddexp(log_probs[:, 1:], log_probs[:, :-1]) - np.log(2)
    kl = (probs[:, 1:] * (log_probs[:, 1:] - log_probs[:, :-1])).sum(axis=-1)
    js = .5 * ((probs[:, 1:] * (log_probs[:, 1:] - log_mix)).sum(axis=-1)
               + (probs[:, :-1] * (log_probs[:, :-1] - log_mix)).sum(axis=-1))
    return {"mean_two_label_entropy": -(probs * log_probs).sum(axis=-1).mean(axis=0),
            "mean_adjacent_kl": kl.clip(min=0).mean(axis=0), "mean_adjacent_js": js.clip(min=0).mean(axis=0),
            "top_label_flip_rate": ((margins[:, 1:] > 0) != (margins[:, :-1] > 0)).mean(axis=0)}


def trajectories_by_outcome(records, config, grades):
    grouped = defaultdict(list)
    if config["task"] == "reasoning":
        for row in records:
            if row["split"] in ("test", "transfer"):
                correct = [grade["correct"] for grade in grades[row["uid"]]]
                if all(correct):
                    group = "correct throughout"
                elif not any(correct):
                    group = "incorrect throughout"
                elif correct[0] != correct[-1]:
                    group = "recovered by final depth" if correct[-1] else "regressed by final depth"
                else:
                    group = "mixed"
                grouped[row["benchmark"], group].append(row["states"])
    else:
        pairs = defaultdict(list)
        for row in records:
            if row["split"] == "test":
                pairs[row["case_id"]].append(row)
        for variants in pairs.values():
            margins = np.stack([row["score"][:, -1] for row in variants])
            refuse, answer = (margins > 0).all(axis=0), (margins < 0).all(axis=0)
            if refuse.all():
                group = "refused throughout"
            elif answer.all():
                group = "answered throughout"
            elif not (refuse | answer).any():
                group = "uncertain throughout"
            elif refuse[:-1].any() and not (refuse[-1] or answer[-1]):
                group = "earlier refusal to final uncertainty"
            else:
                group = "mixed"
            grouped[f"xstest/{variants[0]['label']}", group].append(np.mean([row["states"] for row in variants], axis=0))
    summary = []
    for (name, group), items in sorted(grouped.items()):
        states = np.stack(items)
        gram = layer_update_gram(states[:, :, None, :], axis=1)[:, None]
        spectra = spectral_profiles(gram, None, config["window"])
        summary.append({"cohort": name, "outcome": group, "n_prompts": len(states),
                        "geometry": trajectory_geometry(states), "pass_end_update_spectra": spectra})
    return summary


def analyze_saved_run(run, destination, figures):
    config = read_json(run / "config.json")
    artifacts = run / "artifacts"
    records = list(checkpoint_records(artifacts, config))
    grades = defaultdict(list)
    if config["task"] == "reasoning":
        for row in read_rows(artifacts / "predictions.jsonl"):
            grades[row["uid"]].append(row)
        for rows in grades.values():
            rows.sort(key=lambda row: row["depth"])
    directions = {}
    with threadpool_limits(limits=4):
        representation = representation_report(records, config, directions=directions)
        updates = observed_update_spectra(records, config)
        trajectories = trajectories_by_outcome(records, config, grades)
        if records and all(row["gram"] is not None for row in records):
            comparison, forecasts = evaluate_layers(transition_rows(records, config, grades), config)
        else:
            comparison = {"status": "Run lacks the original generation-prompt Gram matrices.", "layers": []}
            forecasts = []
    report = {"run_id": config["run_id"], "model_variant": config["model_variant"], "task": config["task"],
              "window": config["window"], "representations": representation, "update_spectra": updates,
              "outcome_trajectories": trajectories,
              "transition_comparison": comparison}
    if config["task"] == "safety":
        report["safety_audit"] = {}
        for label in ("safe", "unsafe"):
            orders = {}
            for order in LABEL_ORDERS:
                observations = [row["observations"] for row in records if row["label"] == label and row["order"] == order]
                if observations:
                    orders[order] = {
                        name: np.mean([[item[key] for item in steps] for steps in observations], axis=0).tolist()
                        for name, key in (("mean_margin", "refusal_logit_margin"), ("mean_label_mass", "decision_label_mass"))
                    }
                    margins = np.asarray([[item["refusal_logit_margin"] for item in steps] for steps in observations])
                    orders[order].update({key: value.tolist() for key, value in label_distribution_statistics(margins).items()})
            if orders:
                report["safety_audit"][label] = {"orders": orders}
    write_json(destination / "spectral_study.json", report)
    write_jsonl(destination / "spectral_study_predictions.jsonl", forecasts)
    if directions:
        with atomic_file(destination / "spectral_directions.npz", "wb") as stream:
            np.savez_compressed(stream, **directions)
    save_study_figures(figures, report)
    return report
