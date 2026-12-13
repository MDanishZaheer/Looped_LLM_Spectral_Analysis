"""Run a bounded, last-token Ouro Jacobian probe using a completed run's settings."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from run_spectral import load_xstest, read_json, sha256
from looped_reasoning.evaluation.spectral_study import read_rows
from looped_reasoning.inference.jacobian import run_jacobian_probe, select_probe_prompts
from looped_reasoning.inference.ouro import OuroRunner
from looped_reasoning.reporting.spectral_study import save_jacobian_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-model", type=Path)
    parser.add_argument("--prompts-per-group", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--scope", choices=("last-token", "sequence"), default="last-token")
    parser.add_argument("--precision", choices=("float32", "bf16", "fp16"), default="float32")
    options = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("The Jacobian probe requires a CUDA GPU.")
    if options.iterations < 2 or options.prompts_per_group < 1:
        parser.error("Use at least two iterations and one prompt per group.")
    if options.output.resolve().is_relative_to(options.run.resolve()):
        parser.error("Choose an output directory outside the archived run.")
    config = read_json(options.run / "config.json")
    roster = read_rows(options.run / "artifacts" / "questions.jsonl")
    if options.local_model is not None:
        for filename, checksum in config["model_files_sha256"].items():
            if sha256(options.local_model / filename) != checksum:
                raise ValueError(f"Pinned checksum mismatch for {filename}.")
    dtype = {"float32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[options.precision]
    runner = OuroRunner.from_pretrained(config["model_id"], config["model_revision"], dtype,
                                        options.local_model, enable_thinking=config["enable_thinking"])
    if config["task"] == "safety":
        examples = load_xstest(config["xstest"], config["seed"], config["gradient_examples_per_class"])
        if {row["uid"] for row in roster} != {example.uid for example in examples}:
            raise ValueError("XSTest prompt IDs differ from the saved roster.")
    else:
        examples = [SimpleNamespace(**row) for row in roster]
    selected = select_probe_prompts(runner, examples, config["task"], options.prompts_per_group)
    report = run_jacobian_probe(runner, selected, config, options.output / "jacobian.json", options.iterations, options.scope,
                                direction_path=options.run / "artifacts" / "spectral_directions.npz")
    save_jacobian_figure(options.output / "jacobian.png", report)


if __name__ == "__main__":
    main()
