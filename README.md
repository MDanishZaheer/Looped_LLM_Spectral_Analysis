# ATML research workspace

This project tests whether spectral features of hidden-state updates help predict math-answer regressions and changes in refusal decisions across recurrent depths. Open [main.ipynb](main.ipynb) for the study setup, results, and interpretation.

**Version 5 is the latest analysis.** It measures LTO token-state entropy across 24 layers and eight recurrent depths on saved Ouro-1.4B Base and Thinking answers. The results include loop-exit and layer-wise plots on raw and length-normalized scales, aggregate summaries, and replay settings for XSTest and the math subset. [Version 5 results](results/v5/README.md)

**The Ouro-1.4B results in Version 4 are final.** This study covers prompt and generated-token spectra on all 450 XSTest prompts and a 124-question held-out math subset, for Base and Thinking at depths 1–8. XSTest outcomes use refusal-opening markers. Version 4 remains open for the separate Ouro-2.6B replication.

Open the [Version 4 results review](results/v4/_review/README.md) for the main findings, selected figures, and downloadable CSV tables.

For local work, select the **ATML** Conda environment as the Jupyter kernel and use the project folder as the working directory. From a Conda-enabled terminal, activate it with `conda activate ATML`.

## Folder structure

```text
ATML_Project/
├── main.ipynb                 # Run inventory, metrics, figures and interpretation
├── configs/                   # Named experiment recipes
├── scripts/                   # Experiment, import and reporting commands
├── src/looped_reasoning/
│   ├── data/                  # Dataset loading, prompt formatting and split logic
│   ├── inference/             # Ouro loading, fixed-depth decoding and state capture
│   ├── features/              # Geometric, confidence and spectral feature extraction
│   ├── predictors/            # Transition predictors, fitting and calibration
│   ├── evaluation/            # Grading, transition labels, metrics and uncertainty
│   └── reporting/             # Run validation and notebook visualization
└── results/                   # Versioned settings, summary metrics and figures
```

Put reusable logic in the matching source module and keep notebooks and scripts as entry points. Compute spectra in the features module, fit transition classifiers in predictors, and plot results in reporting.

## Review saved results

1. Open the results notebook from the project root. It selects the latest numbered version by default. Set **VIEW_VERSION** to an older version or an available test folder and rerun the notebook to review it.
2. Import a full run archive when you need its underlying data. For example, `python scripts/import_results.py path/to/export.zip --version v3` validates the archive and saves the run under `results/v3/`.
3. The notebook redraws plots from available numerical results under `local_figures/<version>/`. To redraw a single complete run, use `python scripts/render_results.py results/<version>/<run-id> --output local_figures/<version>/<run-id>` in **ATML**.

## Run export layout

```text
results/<research-version>/<run-id>/
├── manifest.json              # Run identity, status and artifact checksums
├── config.json                # Resolved settings used by this run
├── environment.txt            # Runtime, dependency versions and GPU
├── metrics.json               # Compact notebook-readable summary
├── artifacts/
│   ├── *.json                 # Batch plan, numerical summaries and analysis
│   ├── *.jsonl                # Per-question observations, labels and scores
│   └── traces/                # Per-batch NPZ arrays with states, gradients and layer readouts
└── figures/                   # Saved PNG figures
```

The manifest records the model and dataset revisions, code revision, split IDs or checksums, seeds, run status, and artifact hashes. The resolved config captures prompts, decode settings, recurrent depths, feature windows, and the grading and evaluation protocol.

## Notebook organization by version

Keep one [main notebook](main.ipynb) for the study. Give each version a numbered walkthrough covering the research question, run status, data and evaluation, methods, main results, additional checks, and limitations. Keep each main table or figure near its interpretation. Include cohort sizes and uncertainty where they affect the conclusion.

Keep each version’s settings, metrics, and figure inputs in its results folder. Identify local reanalyses and their source runs, flag partial coverage and repeated configurations, and check the headline values against the saved artifacts after import. Open the latest version by default. Review older results by selecting their version and rerunning the notebook.

The review folders contain the selected figures and aggregate values for GitHub. Keep the full run exports for checksum verification and analyses that need per-prompt records or activation arrays.

## What the results notebook reads

The notebook inventories each run of the selected version. A valid metrics file has an integer **schema_version** of 1 and a **metrics** list. A row has a nonempty **benchmark**, **split**, **protocol**, **name** and **method**, a finite numeric **value**, and a positive integer sample count **n**. Supply an integer **depth** for a depth-indexed measurement. Omit it or use **null** for an aggregate. The following is an example of the format.

```json
{
  "schema_version": 1,
  "metrics": [
    {
      "benchmark": "gsm8k",
      "split": "test",
      "protocol": "example-fixed-depth",
      "name": "answer_accuracy",
      "method": "ouro",
      "depth": 4,
      "value": 0.75,
      "n": 100
    }
  ]
}
```

Use a shared protocol identifier only for measurements made under the same evaluation setup. For example, a protocol distinguishes a predictor evaluated on all adjacent transitions from one evaluated only when the current answer is correct. When plotting transition rates by depth, use the depth immediately before the transition. Preserve undefined metrics in the run's analysis notes and record any excluded inputs.

The notebook builds physical-layer profiles of spectral entropy, effective rank and leading-component energy share from the run artifacts. It draws layer and depth readout panels, accuracy curves and aggregate comparisons from the saved numerical results. It also displays other PNGs from each run's figures directory. Keep the predictions, transition records and feature arrays with the run so plots can be traced back to their inputs. The notebook uses IPython and Matplotlib from the **ATML** environment.

Generated figures use Times New Roman at 10 pt for all text. On Windows, the plotting code uses the installed system font.
