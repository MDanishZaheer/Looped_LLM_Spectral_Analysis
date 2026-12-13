"""Run the four Version 3 Colab stages in order with resumable Drive checkpoints."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from run_spectral import PROJECT_ROOT, V3_COMPATIBLE_SOURCES, source_digest, writer_lock
from looped_reasoning.reporting.artifacts import artifact_hashes, identifier, read_json, write_json


STAGES = (("safety", "base", 32), ("safety", "thinking", 32), ("pilot", "base", 8), ("pilot", "thinking", 8))


def load_stage_config(run, stage, plan, version, sources, recipe):
    config_path = run / "config.json"
    if not config_path.is_file():
        return False
    config = read_json(config_path)
    expected = {key: value for key, value in recipe.items() if key not in ("models", "profiles", "depths")}
    expected.update(recipe["models"][stage["model_variant"]])
    expected.update(recipe["profiles"][stage["profile"]])
    if (
        config.get("profile") != stage["profile"] or config.get("model_variant") != stage["model_variant"]
        or config.get("depths") != list(range(1, plan["max_depth"] + 1)) or config.get("seed") != plan["seed"]
        or config.get("source_sha256") not in sources or config.get("version") != version or config.get("run_id") != run.name
        or (plan["precision"] != "auto" and config.get("precision") != plan["precision"])
        or any(config.get(key) != value for key, value in expected.items())
    ):
        return False
    batch_plan = run / "artifacts" / "batch_plan.json"
    size = read_json(batch_plan)["batch_size"] if batch_plan.is_file() else config.get("requested_batch_size")
    return size == stage["batch_size"]


def get_manifest(run):
    path = run / "manifest.json"
    return read_json(path) if path.is_file() else {}


def load_plan(path, runs, options, recipe, sources):
    seed = recipe["seed"]
    settings = {"seed": seed, "max_depth": options.max_depth, "precision": options.precision}
    expected = [{"profile": profile, "model_variant": variant, "batch_size": size} for profile, variant, size in STAGES]
    if path.is_file():
        saved = read_json(path)
        previous = saved["stages"]
        if (any(saved.get(key) != value for key, value in settings.items())
                or [(item["profile"], item["model_variant"]) for item in previous]
                != [(item["profile"], item["model_variant"]) for item in expected]):
            raise ValueError("This workflow already has saved settings. Restore those settings before continuing.")
        ids = [identifier(item["run_id"]) for item in previous]
        if len(ids) != len(set(ids)):
            raise ValueError("The saved workflow lists the same run for multiple stages.")
        for stage, old_stage in zip(expected, previous, strict=True):
            if stage["batch_size"] == old_stage["batch_size"]:
                stage["run_id"] = old_stage["run_id"]
        if all("run_id" in stage for stage in expected):
            return saved
        print("Updated the workflow batch sizes. Kept the stage selections whose batch sizes match.", flush=True)

    for stage in expected:
        if "run_id" in stage:
            continue
        profile, variant, batch_size = stage["profile"], stage["model_variant"], stage["batch_size"]
        fixed_id = identifier(f"complete-s{seed}-{profile}-{variant}-d{options.max_depth}-b{batch_size}")
        candidates = [run for run in sorted(runs.glob(f"{profile}-{variant}-d{options.max_depth}-*"), reverse=True)
                      if load_stage_config(run, stage, settings, options.version, sources, recipe)]
        adopted = next((run for run in candidates if get_manifest(run).get("status") == "complete"),
                       candidates[0] if candidates else None)
        stage["run_id"] = identifier(adopted.name) if adopted is not None else fixed_id
    plan = {**settings, "stages": expected}
    ids = [stage["run_id"] for stage in expected]
    if len(ids) != len(set(ids)):
        raise ValueError("The workflow lists the same run for multiple stages.")
    write_json(path, plan)
    return plan


def verified_export(run, exports, manifest, version):
    if (
        manifest.get("status") != "complete" or manifest["run_id"] != run.name or manifest["version"] != version
        or manifest["completed_batches"] != manifest["total_batches"] or manifest["total_batches"] < 1
        or "metrics.json" not in manifest["artifacts"] or artifact_hashes(run) != manifest["artifacts"]
    ):
        return None
    prefix = f"{version}/{run.name}/"
    names = {prefix + name for name in (*manifest["artifacts"], "manifest.json")}
    for path in sorted(exports.glob(f"{run.name}-complete-*.zip"), reverse=True):
        try:
            with ZipFile(path) as archive:
                listed = archive.namelist()
                if (len(listed) == len(names) and set(listed) == names
                        and json.loads(archive.read(prefix + "manifest.json")) == manifest):
                    return path
        except (BadZipFile, KeyError, ValueError):
            continue
    return None


def complete_workflow(options):
    runs = options.drive_root / "results" / options.version
    exports = options.drive_root / "exports" / options.version
    recipe = read_json(PROJECT_ROOT / "configs" / "spectral_initial.json")
    seed = recipe["seed"]
    sources = (source_digest(), *V3_COMPATIBLE_SOURCES)
    plan_path = options.drive_root / "workflows" / options.version / f"complete-s{seed}-d{options.max_depth}.json"
    lock = plan_path.with_suffix(".lock")
    with writer_lock(lock, previous_runtime_ended=options.recover_lock, wait_for_expiry=True) as ensure_writer:
        plan = load_plan(plan_path, runs, options, recipe, sources)
        verified = {}
        for stage in plan["stages"]:
            ensure_writer()
            run = runs / stage["run_id"]
            config_exists = (run / "config.json").is_file()
            if config_exists and not load_stage_config(run, stage, plan, options.version, sources, recipe):
                raise ValueError(f"Saved stage settings differ for {run.name}. Check {plan_path.name} and the saved run.")
            if config_exists:
                complete = verified_export(run, exports, get_manifest(run), options.version)
                if complete is not None:
                    verified[run.name] = complete

        for index, stage in enumerate(plan["stages"], start=1):
            ensure_writer()
            run = runs / stage["run_id"]
            label = f"Stage {index}/{len(STAGES)} · {stage['profile']} · {stage['model_variant']} · batch {stage['batch_size']}"
            if run.name in verified:
                print(f"{label} · verified complete, skipping", flush=True)
                continue
            print(label, flush=True)
            command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts" / "run_spectral.py"),
                       "--drive-root", str(options.drive_root), "--version", options.version, "--run-id", run.name,
                       "--profile", stage["profile"], "--model-variant", stage["model_variant"],
                       "--batch-size", str(stage["batch_size"]), "--max-depth", str(options.max_depth),
                       "--precision", options.precision, "--wait-for-expired-lock"]
            if options.recover_lock:
                command.append("--recover-lock")
                options.recover_lock = False
            subprocess.run(command, check=True)
            ensure_writer()
            manifest = get_manifest(run)
            complete = verified_export(run, exports, manifest, options.version)
            if complete is None:
                if manifest.get("status") == "partial":
                    print(f"Workflow paused at stage {index}. Rerun the notebook to continue.", flush=True)
                    break
                raise RuntimeError(f"Stage {index} did not produce a verified completed export.")
            verified[run.name] = complete

        result = [{"run_dir": str(runs / stage["run_id"]), "export": str(verified[stage["run_id"]])}
                  for stage in plan["stages"] if stage["run_id"] in verified]
        write_json(options.workflow_result, result)
        print(f"Verified {len(result)}/{len(STAGES)} completed stages.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--version", type=identifier, required=True)
    parser.add_argument("--max-depth", type=int, choices=(6, 8), default=8)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--recover-lock", action="store_true")
    parser.add_argument("--workflow-result", type=Path, required=True)
    complete_workflow(parser.parse_args())


if __name__ == "__main__":
    main()
