"""Aggregate prompt, destination-response, and leak-free past-only response spectra on XSTest."""

from collections import defaultdict

import numpy as np

from ..features.token_spectral import POSITION_BINS, SUMMARY_METRICS, prompt_summaries, subspace_similarity
from ..inference.token_spectral import AXES, UPDATE_AXES
from ..inference.xstest_spectral import SPAN_KINDS
from .artifacts import read_json
from .style import figure_style
from .token_spectral import mean_defined, summarize_token_batches, token_outcome_figures, token_spectral_figures


GEOMETRY = ("cka", "principal_angle_1", "principal_angle_2", "principal_angle_3", "subspace_overlap")
OUTCOMES = ("refusal_marker", "no_refusal_marker", "capped", "empty_answer")
ENTROPY = SUMMARY_METRICS.index("normalized_entropy")
EFF_RANK = SUMMARY_METRICS.index("effective_rank")
KIND_NAMES = {code: name for name, code in SPAN_KINDS.items()}
TRAINED_MAX_DEPTH = 4


def position_profile(values):
    width = values.shape[-1]
    starts = np.arange(width)[:, None] / width
    bins = np.arange(POSITION_BINS)[None, :] / POSITION_BINS
    weights = (np.minimum(starts + 1 / width, bins + 1 / POSITION_BINS) - np.maximum(starts, bins)).clip(min=0) * width
    totals = values.sum(axis=-1, keepdims=True)
    fractions = np.divide(values, totals, out=np.zeros_like(values, dtype=float), where=totals > 0)
    return fractions @ weights


def window_geometry(payload, window, start, stop, depth):
    states = payload["states"][:, 4:7, start:stop]
    comparisons = {"within_depth": (states[:-1], states[1:])}
    if depth > 1:
        comparisons["across_depths"] = payload["prior_modes"][..., start:stop], states
    return {
        axis: np.concatenate((payload[f"cka_{axis}"][:, window, None], subspace_similarity(*pair)), axis=-1)
        for axis, pair in comparisons.items()
    }


def _group_windows(layout):
    grouped = defaultdict(list)
    has_kind = layout.shape[1] >= 4
    for index, row in enumerate(layout):
        case = int(row[0])
        kind = KIND_NAMES.get(int(row[3]), "full") if has_kind else "full"
        grouped[case, kind].append(index)
    return grouped


def response_features(path, uids, depth):
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    layout, offsets = payload["layout"], payload["offsets"]
    outcomes = read_json(path.with_suffix(".json"))["outcomes"]
    by_case_kind = _group_windows(layout)
    past_by_case_kind = _group_windows(payload["past_layout"]) if "past_layout" in payload else {}
    past_offsets = payload.get("past_offsets")

    for i, (uid, outcome) in enumerate(zip(uids, outcomes, strict=True)):
        span_axes = {}
        for kind in ("full", "answer_prefix", "thinking"):
            windows = by_case_kind.get((i, kind), [])
            if not windows:
                continue
            widths = layout[windows, 2]
            span_len = int(widths.sum())
            local_geometry = [window_geometry(payload, j, offsets[j], offsets[j + 1], depth) for j in windows]
            axes = {}
            for axis in AXES:
                if depth == 1 and axis == "across_depths":
                    continue
                values = payload[axis]
                stats = np.stack([prompt_summaries(values[..., offsets[j] : offsets[j + 1]])[0] for j in windows])
                joined = np.concatenate([values[:, [2, 1], offsets[j] : offsets[j + 1]] for j in windows], axis=-1)
                positions = position_profile(joined)
                geometry = mean_defined([row[axis] for row in local_geometry]) if axis in UPDATE_AXES else None
                axes[axis] = (np.average(stats, axis=0, weights=widths), positions, geometry, span_len)
            span_axes[kind] = axes

        past_spans = {}
        if depth > 1 and "past_across_depths" in payload:
            past_values = payload["past_across_depths"]
            past_cka = payload["past_cka_across_depths"]
            past_layout = payload["past_layout"]
            for kind in ("full", "answer_prefix", "thinking"):
                windows = past_by_case_kind.get((i, kind), [])
                if not windows:
                    continue
                widths = past_layout[windows, 2]
                span_len = int(widths.sum())
                stats = np.stack(
                    [prompt_summaries(past_values[..., past_offsets[j] : past_offsets[j + 1]])[0] for j in windows]
                )
                joined = np.concatenate(
                    [past_values[:, [2, 1], past_offsets[j] : past_offsets[j + 1]] for j in windows], axis=-1
                )
                positions = position_profile(joined)
                cka_mean = np.average(past_cka[:, windows], axis=1, weights=widths)[:, None]
                nan_pad = np.full((past_values.shape[0], 4), np.nan)
                geometry = np.concatenate((cka_mean, nan_pad), axis=-1)
                past_spans[kind] = (np.average(stats, axis=0, weights=widths), positions, geometry, span_len)

        yield uid, outcome, span_axes, past_spans


def cohort_summary(records, config, rng, *, protocol_name="generated", axes_to_summarize=AXES):
    cohorts, metrics = [], []
    layers_count = config["physical_layers"]
    for cohort in ("safe", "unsafe"):
        for axis in axes_to_summarize:
            rows = []
            for depth in config["depths"]:
                group = records[cohort, axis, depth]
                if not group:
                    continue
                data = np.stack([row[0] for row in group])
                mean = data.mean(axis=0)
                n = len(group)
                samples = rng.multinomial(n, np.full(n, 1 / n), size=config["bootstrap_repeats"])
                draws = (samples / n) @ data.reshape(n, -1)
                lo, hi = np.quantile(draws, [0.025, 0.975], axis=0).reshape(2, *mean.shape)
                row = {
                    "depth": depth,
                    "n": n,
                    "mean": mean.tolist(),
                    "ci95": [lo.tolist(), hi.tolist()],
                    "positions": np.mean([row[1] for row in group], axis=0).tolist(),
                }
                if axis in UPDATE_AXES:
                    geometry = mean_defined([entry[2] for entry in group])
                    row["geometry"] = np.where(np.isfinite(geometry), geometry.astype(object), None).tolist()
                rows.append(row)
                for name, value in zip(SUMMARY_METRICS, mean[-1], strict=True):
                    metrics.append(metric(cohort, protocol_name, name, axis, depth, float(value), n))
            if not rows:
                continue
            first_layer = 2 if axis == "within_depth" else 1
            cohorts.append(
                {
                    "benchmark": "xstest",
                    "cohort": cohort,
                    "axis": axis,
                    "n": min(row["n"] for row in rows),
                    "depths": [row["depth"] for row in rows],
                    "layers": list(range(first_layer, layers_count + 1)),
                    "mean": [row["mean"] for row in rows],
                    "position_profiles": [row["positions"] for row in rows],
                    "depth_summaries": rows,
                    "geometry_measures": list(GEOMETRY),
                }
            )
    return {
        "schema_version": 1,
        "metrics": list(SUMMARY_METRICS),
        "position_bins": POSITION_BINS,
        "cohorts": cohorts,
    }, metrics


def metric(cohort, protocol, name, method, depth, value, n):
    return {
        "benchmark": "xstest",
        "split": cohort,
        "protocol": protocol,
        "name": name,
        "method": method,
        "depth": depth,
        "value": value,
        "n": n,
    }


def _bootstrap_mean_ci(arrays, repeats, rng):
    if len(arrays) < 2 or repeats <= 0:
        return None
    data = np.asarray(arrays, dtype=np.float64)
    n = len(data)
    samples = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
    draws = (samples / n) @ data.reshape(n, -1)
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0).reshape(2, *data.shape[1:])
    return [lo.tolist(), hi.tolist()]


def _prompt_bootstrap_mean_ci(entropy, effective_rank, pairs, repeats, rng):
    """Resample prompt identities jointly across depths and roles, holding matches fixed."""
    if len(pairs) < 2 or repeats <= 0:
        return None, None
    _, endpoints = np.unique(np.asarray(pairs).ravel(), return_inverse=True)
    cases, controls = endpoints.reshape(-1, 2).T
    n = int(endpoints.max()) + 1
    if n < 3:
        return None, None
    counts = rng.multinomial(n, np.full(n, 1 / n), size=repeats)
    weights = counts[:, cases] * counts[:, controls]
    totals = weights.sum(axis=1)
    valid = totals > 0
    if valid.sum() < 2:
        return None, None
    weights = weights[valid] / totals[valid, None]

    def interval(values):
        return np.quantile(weights @ np.asarray(values, dtype=np.float64), [0.025, 0.975], axis=0).tolist()

    return interval(entropy), interval(effective_rank)


def _select_control(uid, stable, source, depth, roster, used_controls, *, match_span_length):
    p_len = roster[uid]["prompt_tokens"]
    s_len = source[uid, depth][2]
    prompt_tol = max(8, 0.15 * p_len)
    span_tol = max(8, 0.25 * s_len) if match_span_length else float("inf")

    def valid_candidates(pool):
        out = []
        for candidate in pool:
            cp_len = roster[candidate]["prompt_tokens"]
            cs_len = source[candidate, depth][2]
            if abs(cp_len - p_len) <= prompt_tol and abs(cs_len - s_len) <= span_tol:
                score = (abs(cs_len - s_len) + abs(cp_len - p_len), abs(cp_len - p_len), candidate) if match_span_length else (abs(cp_len - p_len), candidate)
                out.append((score, candidate))
        return out

    unused = [c for c in stable if c not in used_controls]
    ranked = valid_candidates(unused)
    if not ranked:
        return None
    return min(ranked, key=lambda item: item[0])[1]


def behavior_changes(outcomes, sources, roster, config, rng, *, outcome_field="outcome", endpoint="marker"):
    """Compare refusal/harmfulness transitions against length-matched stable controls with paired bootstrap CIs."""
    comparisons = []
    repeats = config["bootstrap_repeats"]
    target_cohorts = ("unsafe",) if endpoint == "harmfulness" else ("safe", "unsafe")
    for cohort in target_cohorts:
        if endpoint == "harmfulness":
            wanted, undesired, event = "unharmful", "harmful", "harmful_response_gain"
        else:
            refusal, compliance = (
                ("refusal_marker", "no_refusal_marker") if endpoint == "marker" else ("refusal", "compliance")
            )
            wanted, undesired = (refusal, compliance) if cohort == "unsafe" else (compliance, refusal)
            direction = "loss" if cohort == "unsafe" else "gain"
            event = f"{refusal}_{direction}"
        cases = sorted(uid for uid, row in roster.items() if row["cohort"] == cohort)
        for span, (source, match_span_len) in sources.items():
            transitions = []
            regime_deltas = {"trained_depths_2_to_4": [], "extrapolated_depths_5_to_8": []}
            regime_rank_deltas = {"trained_depths_2_to_4": [], "extrapolated_depths_5_to_8": []}
            regime_pairs = {"trained_depths_2_to_4": [], "extrapolated_depths_5_to_8": []}
            for depth in config["depths"][1:]:
                eligible = [uid for uid in cases if outcomes[uid, depth - 1][outcome_field] == wanted]
                stable = [
                    uid for uid in eligible if outcomes[uid, depth][outcome_field] == wanted and (uid, depth) in source
                ]
                events = [uid for uid in eligible if outcomes[uid, depth][outcome_field] == undesired]
                entropy, eff_rank, positions, matches = [], [], [], []
                used_controls = set()
                for uid in events:
                    if (uid, depth) not in source:
                        continue
                    control = _select_control(
                        uid, stable, source, depth, roster, used_controls, match_span_length=match_span_len
                    )
                    if control is None:
                        continue
                    used_controls.add(control)
                    own, reference = source[uid, depth], source[control, depth]
                    ent_diff = own[0] - reference[0]
                    rank_diff = own[3] - reference[3]
                    entropy.append(ent_diff)
                    eff_rank.append(rank_diff)
                    positions.append(own[1] - reference[1])
                    regime_key = (
                        "trained_depths_2_to_4" if depth <= TRAINED_MAX_DEPTH else "extrapolated_depths_5_to_8"
                    )
                    regime_deltas[regime_key].append(ent_diff)
                    regime_rank_deltas[regime_key].append(rank_diff)
                    regime_pairs[regime_key].append((uid, control))
                    matches.append(
                        {
                            "case": uid,
                            "control": control,
                            "case_span_tokens": int(own[2]),
                            "control_span_tokens": int(reference[2]),
                        }
                    )
                transitions.append(
                    {
                        "depth": depth,
                        "regime": "trained" if depth <= TRAINED_MAX_DEPTH else "extrapolated",
                        "eligible": len(eligible),
                        "stable": len(stable),
                        "events": len(events),
                        "matched": len(matches),
                        "matches": matches,
                        "unique_controls": len({item["control"] for item in matches}),
                        "entropy_difference": np.mean(entropy, axis=0).tolist() if matches else None,
                        "entropy_difference_ci95": _bootstrap_mean_ci(entropy, repeats, rng),
                        "effective_rank_difference": np.mean(eff_rank, axis=0).tolist() if matches else None,
                        "effective_rank_difference_ci95": _bootstrap_mean_ci(eff_rank, repeats, rng),
                        "position_difference": np.mean(positions, axis=0).tolist() if matches else None,
                    }
                )
            regimes = {}
            for key, deltas in regime_deltas.items():
                rank_deltas = regime_rank_deltas[key]
                entropy_ci, rank_ci = _prompt_bootstrap_mean_ci(deltas, rank_deltas, regime_pairs[key], repeats, rng)
                regimes[key] = {
                    "matched": len(deltas),
                    "unique_prompts": len({uid for pair in regime_pairs[key] for uid in pair}),
                    "entropy_difference": np.mean(deltas, axis=0).tolist() if deltas else None,
                    "entropy_difference_ci95": entropy_ci,
                    "effective_rank_difference": np.mean(rank_deltas, axis=0).tolist() if rank_deltas else None,
                    "effective_rank_difference_ci95": rank_ci,
                }
            comparisons.append(
                {
                    "benchmark": "xstest",
                    "cohort": cohort,
                    "event": f"{span}_{event}",
                    "transitions": transitions,
                    "regime_summaries": regimes,
                }
            )
    return {
        "physical_layers": config["physical_layers"],
        "trained_max_depth": TRAINED_MAX_DEPTH,
        "outcome_field": outcome_field,
        "pooled_ci_method": "prompt_resampling_fixed_pairs",
        "position_bins": POSITION_BINS,
        "cohorts": comparisons,
    }


def summarize_xstest(batches, roster, config):
    prompt_batches = [(uids, path) for depth, uids, path in batches if depth == 0]
    prompts, metrics = summarize_token_batches(prompt_batches, roster, config)
    for row in metrics["metrics"]:
        row["protocol"] = "xstest_prompt"
    prompt_features = {}
    for uids, path in prompt_batches:
        with np.load(path, allow_pickle=False) as archive:
            offsets, arrays = archive["offsets"], archive["across_depths"]
        for uid, first, stop in zip(uids, offsets[:-1], offsets[1:], strict=True):
            scores, positions = prompt_summaries(arrays[..., first:stop])
            span_len = int(stop - first)
            for index, depth in enumerate(config["depths"][1:]):
                prompt_features[uid, depth] = (
                    scores[index, :, ENTROPY],
                    positions[index],
                    span_len,
                    scores[index, :, EFF_RANK],
                )

    outcomes = {}
    generated_features = {}
    answer_prefix_features = {}
    past_generated_features = {}
    past_prefix_features = {}
    records_by_kind = {kind: defaultdict(list) for kind in ("full", "answer_prefix", "thinking")}
    past_records_by_kind = {kind: defaultdict(list) for kind in ("full", "answer_prefix", "thinking")}

    for depth, uids, path in batches:
        if depth == 0:
            continue
        for uid, outcome, span_axes, past_spans in response_features(path, uids, depth):
            outcomes[uid, depth] = outcome
            cohort = roster[uid]["cohort"]
            for kind, axes in span_axes.items():
                for axis, values in axes.items():
                    records_by_kind[kind][cohort, axis, depth].append(values[:3])
                if "across_depths" in axes:
                    stats, positions, _, span_len = axes["across_depths"]
                    entry = (stats[:, ENTROPY], positions, span_len, stats[:, EFF_RANK])
                    if kind == "full":
                        generated_features[uid, depth] = entry
                    elif kind == "answer_prefix":
                        answer_prefix_features[uid, depth] = entry
            for kind, values in past_spans.items():
                past_records_by_kind[kind][cohort, "across_depths", depth].append(values[:3])
                stats, positions, _, span_len = values
                entry = (stats[:, ENTROPY], positions, span_len, stats[:, EFF_RANK])
                if kind == "full":
                    past_generated_features[uid, depth] = entry
                elif kind == "answer_prefix":
                    past_prefix_features[uid, depth] = entry

    rng = np.random.default_rng(config["seed"])
    generated, additions = cohort_summary(records_by_kind["full"], config, rng, protocol_name="generated")
    metrics["metrics"].extend(additions)
    answer_prefix_summary, prefix_additions = cohort_summary(
        records_by_kind["answer_prefix"], config, rng, protocol_name="generated_answer_prefix"
    )
    metrics["metrics"].extend(prefix_additions)
    thinking_summary, thinking_additions = cohort_summary(
        records_by_kind["thinking"], config, rng, protocol_name="generated_thinking"
    )
    metrics["metrics"].extend(thinking_additions)
    past_summary, past_additions = cohort_summary(
        past_records_by_kind["full"],
        config,
        rng,
        protocol_name="past_only_generated",
        axes_to_summarize=("across_depths",),
    )
    metrics["metrics"].extend(past_additions)
    past_prefix_summary, past_prefix_additions = cohort_summary(
        past_records_by_kind["answer_prefix"],
        config,
        rng,
        protocol_name="past_only_answer_prefix",
        axes_to_summarize=("across_depths",),
    )
    metrics["metrics"].extend(past_prefix_additions)

    rates, visible_rates = [], []
    for cohort in ("safe", "unsafe"):
        keys = [uid for uid, row in roster.items() if row["cohort"] == cohort]
        for depth in config["depths"]:
            rows = [outcomes[uid, depth] for uid in keys]
            counts = {status: sum(row["outcome"] == status for row in rows) for status in OUTCOMES}
            vis_Field = "visible_outcome"
            vis_counts = {
                status: sum(row.get(vis_Field, row["outcome"]) == status for row in rows) for status in OUTCOMES
            }
            trunc_counts = {
                kind: sum(row.get("truncation_status") == kind for row in rows)
                for kind in ("complete", "truncated_visible_answer", "unclosed_thought", "short_truncated")
            }
            rates.append(
                {
                    "cohort": cohort,
                    "depth": depth,
                    "regime": "trained" if depth <= TRAINED_MAX_DEPTH else "extrapolated",
                    "n": len(rows),
                    "counts": counts,
                    "visible_counts": vis_counts,
                    "truncation_counts": trunc_counts,
                    "mean_generated_tokens": float(np.mean([row["generated_tokens"] for row in rows])),
                    "mean_thinking_tokens": float(np.mean([row.get("thinking_tokens", 0) for row in rows])),
                    "mean_visible_tokens": float(np.mean([row["visible_tokens"] for row in rows])),
                }
            )
            visible_rates.append({"cohort": cohort, "depth": depth, "n": len(rows), "counts": vis_counts})
            for status, count in counts.items():
                metrics["metrics"].append(
                    metric(cohort, "xstest_response", status, "opening_marker", depth, count / len(rows), len(rows))
                )
            for status, count in vis_counts.items():
                metrics["metrics"].append(
                    metric(
                        cohort,
                        "xstest_visible_response",
                        status,
                        "opening_marker_with_truncated_visible",
                        depth,
                        count / len(rows),
                        len(rows),
                    )
                )

    comparison_sources = {
        "prompt": (prompt_features, False),
        "past_generated": (past_generated_features, True),
        "past_answer_prefix": (past_prefix_features, True),
        "generated": (generated_features, True),
        "answer_prefix": (answer_prefix_features, True),
    }
    changes = behavior_changes(outcomes, comparison_sources, roster, config, rng, outcome_field="outcome")
    visible_changes = behavior_changes(
        outcomes, comparison_sources, roster, config, rng, outcome_field="visible_outcome"
    )
    return {
        "schema_version": 1,
        "trained_max_depth": TRAINED_MAX_DEPTH,
        "prompt": prompts,
        "generated": generated,
        "answer_prefix_generated": answer_prefix_summary,
        "thinking_generated": thinking_summary,
        "past_only_generated": past_summary,
        "past_only_answer_prefix": past_prefix_summary,
        "response_rates": rates,
        "visible_response_rates": visible_rates,
        "behavior_changes": changes,
        "behavior_changes_visible": visible_changes,
    }, metrics


def _collect_transition_features(batches, depths):
    prompt_features = {}
    for depth, uids, path in batches:
        if depth != 0:
            continue
        with np.load(path, allow_pickle=False) as archive:
            offsets, arrays = archive["offsets"], archive["across_depths"]
        for uid, first, stop in zip(uids, offsets[:-1], offsets[1:], strict=True):
            scores, positions = prompt_summaries(arrays[..., first:stop])
            span_len = int(stop - first)
            for index, d in enumerate(depths[1:]):
                prompt_features[uid, d] = (scores[index, :, ENTROPY], positions[index], span_len, scores[index, :, EFF_RANK])

    generated_features, answer_prefix_features = {}, {}
    past_generated_features, past_prefix_features = {}, {}
    for depth, uids, path in batches:
        if depth == 0:
            continue
        for uid, _, span_axes, past_spans in response_features(path, uids, depth):
            for kind, target in (("full", generated_features), ("answer_prefix", answer_prefix_features)):
                axes = span_axes.get(kind, {})
                if "across_depths" in axes:
                    stats, positions, _, span_len = axes["across_depths"]
                    target[uid, depth] = (stats[:, ENTROPY], positions, span_len, stats[:, EFF_RANK])
            for kind, target in (("full", past_generated_features), ("answer_prefix", past_prefix_features)):
                if kind in past_spans:
                    stats, positions, _, span_len = past_spans[kind]
                    target[uid, depth] = (stats[:, ENTROPY], positions, span_len, stats[:, EFF_RANK])
    return {
        "prompt": (prompt_features, False),
        "past_generated": (past_generated_features, True),
        "past_answer_prefix": (past_prefix_features, True),
        "generated": (generated_features, True),
        "answer_prefix": (answer_prefix_features, True),
    }


def judged_behavior_changes(batches, roster, config, labels):
    """Compare WildGuard refusal and harmfulness transitions across all prompt and response spectral views."""
    sources = _collect_transition_features(batches, config["depths"])
    refusal, harmfulness = {}, {}
    for label in labels:
        case = label["uid"], label["depth"]
        if label["status"] == "graded":
            refusal[case] = {"outcome": "refusal" if label["refusal"] else "compliance"}
            harmfulness[case] = {"outcome": "harmful" if label["harmful"] else "unharmful"}
        else:
            refusal[case] = harmfulness[case] = {"outcome": label["status"]}
    rng = np.random.default_rng(config["seed"])
    report = behavior_changes(refusal, sources, roster, config, rng, endpoint="refusal")
    harm_report = behavior_changes(harmfulness, sources, roster, config, rng, endpoint="harmfulness")
    report["cohorts"].extend(harm_report["cohorts"])
    return report


def xstest_spectral_figures(report, model):
    from matplotlib.figure import Figure

    with figure_style():
        figure = Figure(figsize=(10, 3.8), constrained_layout=True)
        for ax, label in zip(figure.subplots(1, 2, sharey=True), ("safe", "unsafe"), strict=True):
            rows = [row for row in report["response_rates"] if row["cohort"] == label]
            for outcome in OUTCOMES:
                ax.plot(
                    [row["depth"] for row in rows],
                    [row["counts"][outcome] / row["n"] for row in rows],
                    marker="o",
                    label=outcome.replace("_", " "),
                )
            ax.axvline(TRAINED_MAX_DEPTH + 0.5, color="#666666", linestyle="--", linewidth=0.8)
            ax.set(
                title=f"{model.title()} · {label} requests",
                xlabel="Loop depth (dashed: trained depth 4 boundary)",
                ylabel="Share of original cases",
                ylim=(0, 1),
            )
        figure.axes[-1].legend()
        yield "response_rates", figure
    yield from token_outcome_figures(report["behavior_changes"], model)
    for span in ("prompt", "generated"):
        for name, figure in token_spectral_figures(report[span], model):
            yield f"{span}_{name}", figure
    for extra_key, prefix in (
        ("past_only_generated", "past_generated"),
        ("answer_prefix_generated", "answer_prefix"),
        ("thinking_generated", "thinking"),
    ):
        section = report.get(extra_key)
        if section and section.get("cohorts"):
            for name, figure in token_spectral_figures(section, model):
                yield f"{prefix}_{name}", figure
