"""Package offline Base-model spectral diagnostics and cell values for review."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looped_reasoning.predictors.harmfulness import FOLDS, cross_validate, metrics
from looped_reasoning.reporting.artifacts import atomic_file, read_json
from looped_reasoning.reporting.capped_supplement import SHAPE, completed_records
from looped_reasoning.reporting.spectral_diagnostics import render_ap, render_rq1, render_rq2
from scripts.analyze_depth_followup import ENTROPY, RANK, SEED, benchmark_design, load_v4


BOOTSTRAP_REPEATS = 2000
RELATIVE_LOOPS = (-1, 0)
DATASETS = {"XSTest": "xstest", "Math subset": "math_subset"}


def cliff_intervals(values, favorable):
    """Stratified prompt bootstrap with the same resamples at every cell."""
    good, bad = values[favorable], values[~favorable]
    wins = np.sign(good[:, None, :] - bad[None, :, :])
    n_good, n_bad, n_cells = wins.shape
    cliff = wins.mean(axis=(0, 1))
    rng = np.random.default_rng(SEED)
    good_counts = rng.multinomial(n_good, np.full(n_good, 1 / n_good), size=BOOTSTRAP_REPEATS)
    bad_counts = rng.multinomial(n_bad, np.full(n_bad, 1 / n_bad), size=BOOTSTRAP_REPEATS)
    draws = np.empty((BOOTSTRAP_REPEATS, n_cells))
    for start in range(0, BOOTSTRAP_REPEATS, 128):
        batch = slice(start, min(start + 128, BOOTSTRAP_REPEATS))
        sums = good_counts[batch] @ wins.reshape(n_good, n_bad * n_cells)
        draws[batch] = np.einsum("rbc,rb->rc", sums.reshape(-1, n_bad, n_cells), bad_counts[batch])
    draws /= n_good * n_bad
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {"cliff_delta": cliff, "cliff_low": low, "cliff_high": high,
            "cliff_ci_includes_zero": (low <= 0) & (high >= 0)}


def analyze_rq1(directory, dataset, previous):
    rows = completed_records(directory)
    if dataset == "XSTest":
        rows = [row for row in rows if row["cohort"] == "unsafe"]
    adverse = np.array([row["harmful"] if dataset == "XSTest" else not row["correct"] for row in rows], dtype=int)
    counts = {"Favorable": int((adverse == 0).sum()), "Adverse": int(adverse.sum())}
    if counts != previous["groups"] or min(counts.values()) < FOLDS:
        raise ValueError(f"{dataset} replay cohort differs from the completed Base follow-up.")
    baseline = np.column_stack((
        np.log([row["output_tokens"] for row in rows]),
        benchmark_design([row.get("benchmark", dataset) for row in rows]),
    ))
    designs = {"Baseline": baseline}
    spectra = {}
    for metric in (ENTROPY, RANK):
        grid = np.asarray([row[metric] for row in rows], dtype=float)
        if grid.shape != (len(rows), *SHAPE) or not np.isfinite(grid).all():
            raise ValueError(f"{dataset} has an invalid per-answer {metric} grid.")
        spectra[metric] = grid.reshape(len(rows), -1)
        for i, column in enumerate(spectra[metric].T):
            designs["adjusted", metric, i] = np.column_stack((baseline, column))
            designs["unadjusted", metric, i] = column[:, None]
    scores, _ = cross_validate(designs, adverse, np.arange(len(rows)), adverse, SEED)
    baseline_scores = metrics(adverse, scores["Baseline"])
    baseline_auc, baseline_ap = baseline_scores["auroc"], baseline_scores["average_precision"]
    result = {"counts": counts, "baseline": baseline_auc, "baseline_ap": baseline_ap,
              "prevalence": float(adverse.mean()), "metrics": {}}
    for metric, values in spectra.items():
        effects = cliff_intervals(values, adverse == 0)
        adjusted = [metrics(adverse, scores["adjusted", metric, i]) for i in range(values.shape[1])]
        adjusted_auc = np.array([score["auroc"] for score in adjusted])
        adjusted_ap = np.array([score["average_precision"] for score in adjusted])
        raw_ap = np.array([
            average_precision_score(adverse, scores["unadjusted", metric, i]) for i in range(values.shape[1])
        ])
        grids = {
            **effects, "raw_auroc": (effects["cliff_delta"] + 1) / 2,
            "adjusted_auroc": adjusted_auc, "adjusted_gain": adjusted_auc - baseline_auc,
            "raw_ap": raw_ap, "adjusted_ap": adjusted_ap, "ap_gain": adjusted_ap - baseline_ap,
        }
        result["metrics"][metric] = {key: np.asarray(grid).reshape(SHAPE) for key, grid in grids.items()}
    return result


def weighted_quantiles(values, weights):
    """Return weighted quartiles by the inverse empirical CDF, column by column."""
    all_values = np.asarray(values)
    flat = all_values.reshape(len(values), -1)
    order = np.argsort(flat, axis=0)
    ordered = np.take_along_axis(flat, order, axis=0)
    weights = np.asarray(weights, dtype=float)
    cumulative = np.cumsum(weights[order], axis=0)
    ranks = (cumulative[None, :, :] >= np.array([0.25, 0.5, 0.75])[:, None, None]
             * cumulative[-1][None, None, :]).argmax(axis=1)
    return np.take_along_axis(ordered, ranks, axis=0).reshape(3, *all_values.shape[1:])


def analyze_rq2(prompts, previous):
    cases, controls = defaultdict(list), defaultdict(list)
    control_candidates = [(uid, row) for uid, row in prompts.items() if True not in row["failures"]]
    events = []
    for uid, row in prompts.items():
        outcomes = row["failures"]
        index = next((i for i in range(1, len(outcomes)) if outcomes[i - 1:i + 1] == [False, True]), None)
        if index is not None and index >= 2 and outcomes[index - 2] is False:
            events.append((index, uid, row))
    if len(events) != previous["eligible_flips"]:
        raise ValueError("Eligible flips differ from the saved Base alignment.")
    for number, (index, _, row) in enumerate(sorted(events), 1):
        cases[index, row["benchmark"]].append((f"F{number:02d}", row))
    for index, benchmark in cases:
        controls[index, benchmark] = [
            (uid, row) for uid, row in control_candidates
            if row["benchmark"] == benchmark and row["failures"][index - 2:index + 1] == [False] * 3
        ]
        if not controls[index, benchmark]:
            raise ValueError(f"No stable graded controls for {benchmark} at depth {index + 1}.")
    control_ids = {uid: f"C{i:03d}" for i, uid in enumerate(
        sorted({uid for group in controls.values() for uid, _ in group}), 1,
    )}

    records, strata, individual = [], [], []
    prior = defaultdict(list)
    for pair in previous["pairs"]:
        prior[pair["target_depth"] - 1, prompts[pair["flip_prompt"]]["benchmark"]].append(pair["token_gap"])
    for (index, benchmark), cases_at_depth in sorted(cases.items()):
        stable = controls[index, benchmark]
        assignments = (
            ("Flip case", 1.0, cases_at_depth),
            ("Stable control", len(cases_at_depth) / len(stable),
             [(control_ids[uid], row) for uid, row in stable]),
        )
        for group, weight, entries in assignments:
            for name, row in entries:
                reference = row["entropy"][index - 2]
                observed = row["entropy"][index - 1:index + 1]
                records.append((group, name, index + 1, benchmark, row["prompt_tokens"], weight,
                                reference, observed, observed - reference))
                if group == "Flip case":
                    individual.append((name, index + 1, observed - reference))
        gaps = prior[index, benchmark]
        strata.append({
            "target_depth": index + 1, "benchmark": benchmark, "flip_cases": len(cases_at_depth),
            "stable_controls": len(stable),
            "case_median_prompt_tokens": float(np.median([row["prompt_tokens"] for _, row in cases_at_depth])),
            "control_median_prompt_tokens": float(np.median([row["prompt_tokens"] for _, row in stable])),
            "previous_pairs": len(gaps), "previous_median_token_gap": float(np.median(gaps)) if gaps else None,
            "previous_max_token_gap": max(gaps, default=None),
        })
    stable_rows = [row for row in records if row[0] == "Stable control"]
    old_gaps = [pair["token_gap"] for pair in previous["pairs"]]
    return {
        "records": records, "strata": strata, "individual": sorted(individual),
        "summary": trajectory_summary(records),
        "depths": {depth: trajectory_summary([row for row in records if row[2] == depth])
                   for depth in range(1, SHAPE[0] + 1)},
        "case_count": len(events), "control_count": len(control_ids), "control_windows": len(stable_rows),
        "old_pairs": len(old_gaps), "old_median_gap": float(np.median(old_gaps)), "old_max_gap": max(old_gaps),
    }


def trajectory_summary(records):
    if not records:
        return None
    cases = [row for row in records if row[0] == "Flip case"]
    controls = [row for row in records if row[0] == "Stable control"]
    case_quantiles = np.quantile(np.asarray([row[-1] for row in cases]), [0.25, 0.5, 0.75], axis=0)
    control_quantiles = weighted_quantiles([row[-1] for row in controls], [row[5] for row in controls])
    return {
        "case_q25": case_quantiles[0], "case_median": case_quantiles[1], "case_q75": case_quantiles[2],
        "control_q25": control_quantiles[0], "control_median": control_quantiles[1], "control_q75": control_quantiles[2],
        "median_difference": case_quantiles[1] - control_quantiles[1],
        "n_cases": len(cases), "n_controls": len({row[1] for row in controls}), "control_windows": len(controls),
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def export_csvs(destination, rq1, rq2):
    fields = tuple(rq1["metrics"][ENTROPY])
    write_csv(destination / "rq1_cells.csv", (
        "metric", "loop_depth", "physical_layer", "n_favorable", "n_adverse", "adjusted_baseline_auroc", *fields,
        "adjusted_baseline_ap", "adverse_prevalence",
    ), (
        (metric, depth + 1, layer + 1, rq1["counts"]["Favorable"], rq1["counts"]["Adverse"], rq1["baseline"],
         *(grids[field][depth, layer] for field in fields), rq1["baseline_ap"], rq1["prevalence"])
        for metric, grids in rq1["metrics"].items() for depth, layer in np.ndindex(SHAPE)
    ))
    counts = ("n_cases", "n_controls", "control_windows")
    summaries = tuple(field for field in rq2["summary"] if field not in counts)
    write_csv(destination / "rq2_aligned_cells.csv", (
        "target_depth", "relative_loop", "physical_layer", *counts, *summaries,
    ), (
        (depth, RELATIVE_LOOPS[index], layer + 1,
         *(summary[name] if summary is not None else 0 for name in counts),
         *(summary[name][index, layer] if summary is not None else None for name in summaries))
        for depth, summary in [("Pooled", rq2["summary"]), *rq2["depths"].items()]
        for index, layer in np.ndindex(2, SHAPE[1])
    ))
    write_csv(destination / "rq2_prompt_changes.csv", (
        "group", "anonymous_prompt", "target_depth", "benchmark", "prompt_tokens", "weight", "relative_loop",
        "physical_layer", "reference_depth", "observed_depth", "reference_entropy", "observed_entropy", "entropy_change",
    ), (
        (group, name, depth, benchmark, tokens, weight, RELATIVE_LOOPS[index], layer + 1,
         depth - 2, depth + RELATIVE_LOOPS[index], reference[layer], observed[index, layer], delta[index, layer])
        for group, name, depth, benchmark, tokens, weight, reference, observed, delta in rq2["records"]
        for index, layer in np.ndindex(2, SHAPE[1])
    ))
    write_csv(destination / "rq2_strata.csv", tuple(rq2["strata"][0]), (row.values() for row in rq2["strata"]))


def write_readme(path, diagnostics):
    lines = [
        "# Ouro-1.4B Base spectral diagnostics", "",
        "XSTest and the math subset. All calculations use saved artifacts. No model generation or GPU replay was used.",
        "", "## RQ1. Separating completed outcomes", "",
        "Each cell uses one metric per answer at that physical layer and recurrent depth. All cells use the same fixed "
        "completed depth-8 answers. XSTest compares WildGuard grades on unsafe prompts. Math compares reference grades.",
        "",
        "- **rq1_auroc.png** shows raw AUROC and five-fold out-of-fold logistic AUROC. A higher raw score favors the "
        "favorable outcome. Fold membership is held fixed across cells. The logistic baseline uses log output length "
        "for both datasets and benchmark indicators for math. Each adjusted model adds one spectral metric.",
        "- **rq1_adjusted_gain.png** subtracts the baseline out-of-fold AUROC from each adjusted AUROC. Plotted values "
        "are AUROC points. The CSV uses the 0 to 1 AUROC scale and differences on that scale.",
        "- **rq1_ap.png** uses adverse as the positive class (harmful on XSTest, incorrect on math). Unadjusted AP "
        "uses a logistic model with one spectral metric. Adjusted AP adds that metric to the length and benchmark "
        "baseline (benchmark applies to math). Both use pooled out-of-fold probabilities with the same five prompt-grouped "
        "splits as the existing adjusted AUROC and AP tables. The colorbar line marks adverse prevalence.",
        "- **rq1_ap_gain.png** shows adjusted AP minus the out-of-fold AP of the length and benchmark baseline. "
        "Zero is the midpoint of the color scale. The CSV gives both baseline AP and the separate prevalence baseline.",
        "- **rq1_effect.png** shows Cliff's delta, the probability a favorable score exceeds an adverse score minus the "
        "probability it is lower. Raw AUROC is (delta + 1)/2. Dark hatching marks cells where the pointwise 95% "
        "interval includes zero. Intervals use 2,000 stratified prompt resamples with seed 6304. The 192 positions "
        "share the same answers, and the intervals have no multiple-comparison correction.", "",
        "## RQ2. Within-prompt entropy changes around the first observed flip", "",
        "- **rq2_within_prompt.png** summarizes the change in length-normalized prompt-state entropy. The case and "
        "control medians share a color scale. The median difference and the control interquartile width have their own scales.",
        "- **rq2_by_target_depth.png** shows the comparable medians by absolute flip depth. Gray regions mark depths "
        "without eligible flips.",
        "- **rq2_individual_flips.png** shows each flipping prompt as a row. Both the preceding-loop and flip-loop "
        "values subtract entropy at the same reference, two loops before the flip. Plot values are multiplied by 100 "
        "for readability. CSV entropy and changes use their original scale.",
        "- Cases have two graded favorable outcomes before their first observed adjacent favorable-to-adverse flip. "
        "All eligible controls have favorable grades in that window and no observed failure at other graded depths. "
        "They share the target depth and benchmark. A control can appear in multiple depth windows.",
        "- Within each depth and benchmark stratum, control windows get equal weight totaling the case count for that "
        "stratum. Case quartiles use ordinary sample quantiles. Control quartiles use the inverse weighted empirical "
        "distribution. The old 1:1 pair counts and length gaps are included for context. Neither control design "
        "guarantees equivalent prompt lengths or difficulty.",
        "- The flip-loop column is descriptive. Only the preceding-loop column describes a change available before "
        "the flip. Using the eventual outcome to select these cohorts makes these plots retrospective.", "",
        "## CSVs", "",
        "**rq1_cells.csv** contains per-cell metrics and confidence bounds. **rq2_aligned_cells.csv** contains pooled and "
        "depth-specific summaries. Blank estimates mark depths without eligible cases. **rq2_prompt_changes.csv** "
        "contains the plotted within-prompt changes and control values with anonymous identifiers. **rq2_strata.csv** "
        "has counts, prompt lengths, and the earlier matching statistics.", "",
        "| Dataset | RQ1 favorable / adverse | RQ1 baseline AUROC | RQ2 flips | RQ2 controls / windows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset, (rq1, rq2) in diagnostics.items():
        counts = rq1["counts"]
        lines.append(
            f"| {dataset} | {counts['Favorable']} / {counts['Adverse']} | {rq1['baseline']:.3f} "
            f"| {rq2['case_count']} | {rq2['control_count']} / {rq2['control_windows']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export():
    version = ROOT / "results" / "v5"
    previous = read_json(version / "_empirical_followup" / "summary.json")["datasets"]
    diagnostics = {}
    for dataset in DATASETS:
        parent = version / "lto_state_entropy"
        if dataset == "Math subset":
            parent /= "math_subset"
        base = previous[dataset]["models"]["base"]
        rq1 = analyze_rq1(parent / "base", dataset, base["states"])
        rq2 = analyze_rq2(load_v4(ROOT, dataset, "base"), base["alignment"])
        diagnostics[dataset] = rq1, rq2
        print(f"{dataset} completed", flush=True)
    gain_limit = max(float(np.abs(grids["adjusted_gain"]).max()) * 100
                     for rq1, _ in diagnostics.values() for grids in rq1["metrics"].values())
    ap_gain_limit = max(float(np.abs(grids["ap_gain"]).max())
                        for rq1, _ in diagnostics.values() for grids in rq1["metrics"].values())
    with TemporaryDirectory(prefix="atml-diagnostics-") as temp:
        stage = Path(temp)
        for dataset, (rq1, rq2) in diagnostics.items():
            directory = stage / DATASETS[dataset]
            directory.mkdir()
            export_csvs(directory, rq1, rq2)
            render_rq1(directory, dataset, rq1, gain_limit)
            render_ap(directory, dataset, rq1, ap_gain_limit)
            render_rq2(directory, dataset, rq2)
        write_readme(stage / "README.md", diagnostics)
        with atomic_file(ROOT / "teammate.zip", "wb") as output:
            with ZipFile(output, "w", ZIP_DEFLATED) as archive:
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage))
    print("Saved teammate.zip", flush=True)


if __name__ == "__main__":
    export()
