"""Generate Version 3 metrics and figures from an imported run on CPU."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_reasoning.evaluation.spectral_study import analyze_saved_run
from looped_reasoning.reporting.artifacts import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.resolve().is_relative_to(options.run.resolve()):
        parser.error("Keep derived files outside the imported run directory.")
    if read_json(options.run / "manifest.json")["status"] != "complete":
        parser.error("Use a completed run export.")
    report = analyze_saved_run(options.run, options.output, options.output / "figures")
    print(f"{report['model_variant']}: {report['transition_comparison']['status']}")
    print(f"Saved Version 3 analysis to {options.output.resolve()}")


if __name__ == "__main__":
    main()
