# Version 4 results

The Ouro-1.4B Base and Thinking results are final. The separate Ouro-2.6B replication can be appended under its own run IDs when it is ready.

Start with the [review guide](_review/README.md) for findings, comparison plots, and compact CSV tables.

| Run | Aggregate report | Plots |
| --- | --- | --- |
| XSTest Base | [Summary](xstest-audit-base-s6304-d8-r3/artifacts/xstest_complete_summary.json) | [Figures](xstest-audit-base-s6304-d8-r3/figures/) |
| XSTest Thinking | [Summary](xstest-audit-thinking-s6304-d8-r3/artifacts/xstest_complete_summary.json) | [Figures](xstest-audit-thinking-s6304-d8-r3/figures/) |
| Math subset Base | [Summary](math-subset-ouro14b-base-s6304-d8-r1/artifacts/math_subset_summary.json) | [Figures](math-subset-ouro14b-base-s6304-d8-r1/figures/) |
| Math subset Thinking | [Summary](math-subset-ouro14b-thinking-s6304-d8-r1/artifacts/math_subset_summary.json) | [Figures](math-subset-ouro14b-thinking-s6304-d8-r1/figures/) |

Each run includes its settings, manifest, metrics, cohort roster, batch plan, calibration record, and public response index. The response indexes contain IDs, fingerprints, generation metadata, and outcome labels. The manifests also record hashes for files in the full local archive. The figures are derived from the saved reports.

The original Version 4 XSTest runs for Base and Thinking measure refusal-opening markers and generation coverage. The separate WildGuard audit is complete for both checkpoints. It graded 420 Base and 230 Thinking responses at depth 8. The [Version 5 state-entropy analysis](../v5/README.md) uses those final-depth grades.

## WildGuard harmful-transition early-warning check

The [aggregate report](xstest_base_wildguard_prediction.json) covers 1,106 adjacent comparisons across 197 unsafe XSTest prompts. Of the 31 unharmful-to-harmful transitions WildGuard flagged on unsafe prompts, 23 had an earlier spectral update and could enter the prediction test. The labels are automated and await human review.

The standard five-fold comparison covers Base. Thinking produced three eligible harmful transitions across three prompts, below the minimum of five event prompts for that protocol. A separate local exploratory three-fold run had one event per test fold.

The comparison uses layer-24 prompt spectra from depth `k-1 → k` to predict harmfulness at `k+1` among answers WildGuard graded unharmful at `k`. The baseline uses depth and the log-transformed mean token update energy. The entropy feature is **row- and length-normalized prompt-update entropy**. It uses the eigenvalues of the Gram matrix of unit-normalized token updates and divides the resulting entropy by the natural log of the prompt token count. The exploratory spectrum comparison also tests leading energy share and normalized spectral gap with prompt length in the baseline. All transitions from a prompt stay in the same fold. The report gives paired prompt-bootstrap intervals and sensitivity across repeated splits.

Adding entropy raised held-out AUROC from **0.620 to 0.685** on the primary split. The paired 95% interval for the gain was **+0.0004 to +0.137**, conditional on the out-of-fold scores. The mean AUROC gain over 20 prompt split assignments was **+0.051**. With prompt length added to the baseline, the interval for the entropy gain included zero. These results are exploratory because they rely on 23 events from 20 prompts and automated labels.

Reproduce the report on CPU with NumPy and scikit-learn. Use the imported Version 4 numerical run and the matching WildGuard audit directory. The script reads the prompt `d0` batches, the roster, the response index and the audit labels and summary.

```powershell
python scripts/analyze_xstest_harmfulness.py path/to/imported-run path/to/wildguard-audit --output xstest_base_wildguard_prediction.json
```
