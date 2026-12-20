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

The XSTest outcomes measure refusal-opening markers and generation coverage. The planned WildGuard audit will score refusal and harmfulness from the saved visible answers.
