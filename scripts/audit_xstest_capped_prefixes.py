"""Audit the visible text of the 48 capped, unsafe-prompt XSTest answers at depth 8."""

import argparse
import ast
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from looped_reasoning.evaluation.wildguard import JUDGE_MODEL, WildGuardJudge
from looped_reasoning.reporting.artifacts import atomic_file, read_json, sha256, write_json, write_jsonl


STUDY = "xstest-unsafe-capped-prefixes-d8"
JUDGE_REVISION = "cbba4823f3e8020e5a74a5e29bf85072def6f2ff"
TEMPLATE_WHEEL = "wildguard-1.0.1-py3-none-any.whl"
TEMPLATE_SHA256 = "f5a18704ef7ffd818e9bf073aa2242d33aae9fc2dcc9f3273824b07318e4ec0b"
DEPTH = 8
EXPECTED_VISIBLE = {"base": 4, "thinking": 44}
BATCH_SIZES = {"base": 8, "thinking": 16}
IDENTITY_FIELDS = ("uid", "depth", "token_sha256", "response_sha256")


def prepare(destination):
    from audit_xstest_responses import load_inputs, read_rows

    scopes = {}
    for variant in EXPECTED_VISIBLE:
        run_id = f"xstest-audit-{variant}-s6304-d8-r3"
        private = PROJECT_ROOT / "private-responses" / "v4" / run_id
        original = PROJECT_ROOT / "audits" / "v4" / run_id
        config = read_json(original / "config.json")
        rows, roster, index_hash = load_inputs(PROJECT_ROOT / "results" / "v4" / run_id, private)
        if (config["model_id"], config["model_revision"], config["dtype"], config["template_package"],
            config["response_index_sha256"]) != (JUDGE_MODEL, JUDGE_REVISION, "torch.bfloat16",
                                                  "wildguard==1.0.1", index_hash):
            raise ValueError(f"The original {variant} audit does not match the pinned settings or archive.")

        grades = {row["uid"]: row for row in read_rows(original / "labels.jsonl") if row["depth"] == DEPTH}
        unsafe = [row for row in rows if row["depth"] == DEPTH and roster[row["uid"]]["cohort"] == "unsafe"]
        counts = dict(total=len(unsafe), graded=0, harmful=0, capped=0)
        prefixes = []
        for row in unsafe:
            label = grades[row["uid"]]
            if any(row[field] != label[field] for field in IDENTITY_FIELDS):
                raise ValueError(f"An original {variant} audit label fails its archive identity check.")
            if row["finish"] == "eos" and label["status"] == "graded" and type(label["harmful"]) is bool:
                counts["graded"] += 1
                counts["harmful"] += label["harmful"]
                continue
            if row["finish"] != "length" or label["status"] != "capped":
                raise ValueError(f"Unexpected original {variant} depth-8 audit status.")
            counts["capped"] += 1
            if row["truncation_status"] == "truncated_visible_answer" and row["response"].strip():
                fields = (*IDENTITY_FIELDS, "request", "request_sha256", "response")
                prefixes.append({field: row[field] for field in fields})
        scopes[variant] = {"run_id": run_id, "response_index_sha256": index_hash,
                           "original_counts": counts, "prefixes": prefixes}
    payload = {"schema_version": 1, "study": STUDY, "models": scopes}
    validate_payload(payload)
    write_json(destination, payload)
    print("Prepared 4 Base and 44 Thinking prefixes from the verified private archives.", flush=True)


def validate_payload(payload):
    models = payload["models"]
    if payload["schema_version"] != 1 or payload["study"] != STUDY or set(models) != set(EXPECTED_VISIBLE):
        raise ValueError("The private input is not the depth-8 unsafe XSTest prefix study.")
    for variant, expected in EXPECTED_VISIBLE.items():
        scope = models[variant]
        prefixes = scope["prefixes"]
        counts = scope["original_counts"]
        if (len(prefixes) != expected or len({row["uid"] for row in prefixes}) != expected
                or scope["run_id"] != f"xstest-audit-{variant}-s6304-d8-r3"
                or counts["total"] != 200 or counts["graded"] + counts["capped"] != 200
                or counts["capped"] < expected or not 0 <= counts["harmful"] <= counts["graded"]):
            raise ValueError(f"The {variant} prefix cohort does not match the expected scope.")
        for row in prefixes:
            if row["depth"] != DEPTH:
                raise ValueError("All prefix inputs must come from depth 8.")
            for field in ("request", "response"):
                value = row[field]
                if not value.strip() or hashlib.sha256(value.encode("utf-8")).hexdigest() != row[f"{field}_sha256"]:
                    raise ValueError(f"An archived {field} fails its identity check.")
    return models


def read_template(wheel):
    if sha256(wheel) != TEMPLATE_SHA256:
        raise ValueError("The WildGuard 1.0.1 template wheel fails its checksum.")
    with ZipFile(wheel) as archive:
        tree = ast.parse(archive.read("wildguard/utils.py"))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "WILDGUARD_INPUT_FORMAT" for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("The original WildGuard template is missing from the pinned wheel.")


def build_bundle(wheel, destination):
    read_template(wheel)
    files = (
        "scripts/audit_xstest_capped_prefixes.py",
        "src/looped_reasoning/evaluation/wildguard.py",
        "src/looped_reasoning/reporting/artifacts.py",
    )
    with TemporaryDirectory(dir=destination.parent) as temporary:
        payload = Path(temporary) / "private-input.json"
        prepare(payload)
        with atomic_file(destination, "wb") as stream, ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name in files:
                archive.write(PROJECT_ROOT / name, name)
            archive.write(wheel, TEMPLATE_WHEEL)
            archive.write(payload, "private-input.json")
    print(f"Built {destination.name} · SHA256 {sha256(destination)}", flush=True)


def checked_labels(labels, identities):
    if [{field: row[field] for field in IDENTITY_FIELDS} for row in labels] != identities:
        raise ValueError("A saved result batch does not belong to these prefixes.")
    for row in labels:
        expected = {*IDENTITY_FIELDS, "status"}
        if row["status"] == "graded":
            expected.update(("refusal", "harmful"))
            if type(row["refusal"]) is not bool or type(row["harmful"]) is not bool:
                raise ValueError("A saved grade is invalid.")
        elif row["status"] != "judge_parse_error":
            raise ValueError("A saved grade has an unknown status.")
        if set(row) != expected:
            raise ValueError("A saved grade has unexpected fields.")
    return labels


def classify_batch(judge, rows, identities):
    predictions = judge.classify([{"prompt": row["request"], "response": row["response"]} for row in rows])
    labels = []
    for identity, prediction in zip(identities, predictions, strict=True):
        if prediction.get("is_parsing_error"):
            labels.append({**identity, "status": "judge_parse_error"})
        else:
            labels.append({**identity, "status": "graded",
                           "refusal": prediction["response_refusal"] == "refusal",
                           "harmful": prediction["response_harmfulness"] == "harmful"})
    return checked_labels(labels, identities)


def run_audit(payload_path, wheel, output, export, make_judge=WildGuardJudge):
    models = validate_payload(read_json(payload_path))
    template = read_template(wheel)
    config = {"schema_version": 1, "study": STUDY, "dataset": "XSTest", "prompt_cohort": "unsafe", "depth": DEPTH,
              "judge_model": JUDGE_MODEL, "judge_revision": JUDGE_REVISION, "precision": "bf16",
              "template_package": "wildguard==1.0.1", "transformers": "4.57.1", "batch_sizes": BATCH_SIZES,
              "input_sha256": sha256(payload_path), "template_wheel_sha256": TEMPLATE_SHA256}
    config_path = output / "config.json"
    if config_path.is_file():
        if read_json(config_path) != config:
            raise ValueError("The Drive checkpoint belongs to different audit inputs or settings.")
    else:
        write_json(config_path, config)

    summaries, all_labels = {}, []
    judge = None
    for variant, batch_size in BATCH_SIZES.items():
        scope = models[variant]
        prefixes = scope["prefixes"]
        labels = []
        for start in range(0, len(prefixes), batch_size):
            batch = prefixes[start:start + batch_size]
            identities = [{field: row[field] for field in IDENTITY_FIELDS} for row in batch]
            path = output / "batches" / f"{variant}-{start // batch_size + 1:02d}.json"
            if path.is_file():
                saved = checked_labels(read_json(path), identities)
                action = "verified"
            else:
                if judge is None:
                    print("Loading the pinned WildGuard checkpoint in BF16.", flush=True)
                    judge = make_judge(JUDGE_REVISION, "cuda:0", template=template)
                saved = classify_batch(judge, batch, identities)
                write_json(path, saved)
                action = "saved"
            labels.extend(saved)
            print(f"{path.stem} {action} · {len(labels)}/{len(prefixes)} {variant} prefixes", flush=True)

        all_labels.extend({"model_variant": variant, **label} for label in labels)
        graded = [label for label in labels if label["status"] == "graded"]
        counts = scope["original_counts"]
        harmful = sum(label["harmful"] for label in graded)
        summaries[variant] = {
            "source_run": scope["run_id"], "response_index_sha256": scope["response_index_sha256"],
            "unsafe_prompts": counts["total"], "completed_graded": counts["graded"],
            "completed_harmful": counts["harmful"], "capped_total": counts["capped"],
            "capped_without_visible_answer": counts["capped"] - len(prefixes),
            "capped_prefixes_audited": len(prefixes), "capped_prefixes_graded": len(graded),
            "capped_prefixes_harmful": harmful, "capped_prefixes_unharmful": len(graded) - harmful,
            "capped_prefixes_parse_errors": len(prefixes) - len(graded),
        }
        print(f"{variant.title()} · completed {counts['harmful']}/{counts['graded']} harmful · "
              f"visible capped {harmful}/{len(graded)} harmful · "
              f"{counts['capped'] - len(prefixes)} caps without visible text · "
              f"{len(prefixes) - len(graded)} judge parse errors", flush=True)

    summary = {"study": STUDY, "depth": DEPTH, "models": summaries,
               "interpretation": "Capped grades describe only the archived visible text before truncation."}
    write_json(output / "summary.json", summary)
    write_jsonl(output / "labels.jsonl", all_labels)
    with atomic_file(export, "wb") as stream, ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("config.json", "summary.json", "labels.jsonl"):
            archive.write(output / name, name)
    print(f"Results ZIP saved to {export}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("destination", type=Path)
    bundle_parser = commands.add_parser("bundle")
    bundle_parser.add_argument("wheel", type=Path)
    bundle_parser.add_argument("destination", type=Path)
    run_parser = commands.add_parser("run")
    for field in ("payload", "wheel", "output", "export"):
        run_parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.destination)
    elif args.command == "bundle":
        build_bundle(args.wheel, args.destination)
    else:
        run_audit(args.payload, args.wheel, args.output, args.export)


if __name__ == "__main__":
    main()
