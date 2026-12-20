"""Run either Version 4 token-wise study on the pinned Ouro-2.6B checkpoints."""

import argparse
from pathlib import Path

from run_spectral import PROJECT_ROOT, writer_lock
from run_token_spectral import completed_archive, fingerprint, gpu_environment, save_settings

import run_math_subset as math_subset
import run_xstest_spectral as xstest
from looped_reasoning.evaluation.xstest_response_archive import check_private_archive
from looped_reasoning.reporting.artifacts import read_json, sha256


STUDY_RECIPES = {"xstest": "xstest_spectral_v4.json", "math-subset": "math_subset_v4.json"}
VARIANTS = ("base", "thinking")
RUN_PREFIXES = {"xstest": "xstest-audit-ouro26b", "math-subset": "math-subset-ouro26b"}


def replication_settings(study):
    configs = PROJECT_ROOT / "configs"
    recipe = read_json(configs / STUDY_RECIPES[study])
    channel_recipe = read_json(configs / "spectral_initial.json")
    registry = read_json(configs / "ouro_26b.json")
    if (recipe["precision"], recipe["spectral_precision"], recipe["depths"]) != ("bf16", "fp32", list(range(1, 9))):
        raise ValueError("Ouro-2.6B replication requires BF16 inference, FP32 spectra, and depths 1 through 8.")
    recipe.update(
        target_peak_vram_fraction=registry["target_peak_vram_fraction"],
        maximum_peak_vram_fraction=registry["maximum_peak_vram_fraction"],
    )
    roster = None
    if study == "math-subset":
        roster = read_json(configs / "math_subset_roster_v4.json")
        if len(roster) != 124 or fingerprint(roster) != recipe["roster_sha256"]:
            raise ValueError("The math roster must match the frozen 124-question study.")
    return recipe, channel_recipe, registry["models"], roster


def replication_stage(study, recipe, channel_recipe, model, variant, roster):
    if model["physical_layers"] != 48:
        raise ValueError("The selected Ouro-2.6B checkpoint must have 48 physical layers.")
    if study == "xstest":
        config = xstest.stage_config(recipe, channel_recipe, model, variant)
    else:
        config = math_subset.stage_config(recipe, model, variant, roster)
    prefix = RUN_PREFIXES[study]
    return {
        **config,
        "run_id": f"{prefix}-{variant}-s{recipe['seed']}-d{recipe['depths'][-1]}-r1",
        "replication_launcher_sha256": sha256(Path(__file__)),
    }


def workflow(drive_root, study):
    recipe, channel, models, roster = replication_settings(study)
    version = recipe["version"]
    prefix = RUN_PREFIXES[study]
    exports = drive_root / "exports" / version
    lock = drive_root / "workflows" / version / f"{prefix}-r1.lock"
    environment = questions = None
    archives = []
    with writer_lock(lock, wait_for_expiry=True) as ensure_writer:
        for variant in VARIANTS:
            ensure_writer()
            config = replication_stage(study, recipe, channel, models[variant], variant, roster)
            run = drive_root / "results" / version / config["run_id"]
            private = drive_root / "private-responses" / version / config["run_id"]
            if (run / "config.json").is_file():
                save_settings(run / "config.json", config)
            export = completed_archive(run, exports, version)
            if export is not None and check_private_archive(private):
                print(f"{run.name} already complete and verified.", flush=True)
            else:
                if environment is None:
                    environment = gpu_environment()
                print(
                    f"{study} {config['model_id']} · {environment['gpu']} · 48 layers · depths 1–8 · "
                    f"generation cap {config['max_new_tokens']}",
                    flush=True,
                )
                if study == "xstest":
                    export = xstest.execute_stage(
                        run, private, exports, config, channel["profiles"]["safety"]["xstest"],
                        ensure_writer, environment,
                    )
                else:
                    if questions is None:
                        questions = math_subset.load_roster(roster)
                    export = math_subset.execute_stage(
                        run, private, exports, config, questions, roster, environment, ensure_writer,
                    )
            print(f"Export {export}", flush=True)
            archives.append(export)
    return archives


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--study", required=True, choices=tuple(STUDY_RECIPES))
    args = parser.parse_args()
    workflow(args.drive_root, args.study)
