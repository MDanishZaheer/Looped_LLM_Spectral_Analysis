# Version 5 · LTO state entropy on XSTest and the math subset

Version 5 replays the saved Ouro-1.4B Base and Thinking responses from Version 4. Each prompt uses its completed Depth 8 answer as the fixed token sequence across all eight depths. XSTest labels come from WildGuard and math labels come from reference-answer grading. The measurement uses generated-token states after the shared Ouro exit RMSNorm.

The loop-exit figures plot entropy at physical layer 24 across recurrent depths 1–8. Each shows raw nats and length-normalized entropy. The layer-wise figures plot physical layers 1–24, with one panel per recurrent depth. Lines show group medians and bands show interquartile ranges. The XSTest figures group unsafe prompts by WildGuard response grade. The Thinking model has one graded harmful response in this group, shown as a dashed line. The summaries include both safe and unsafe prompts and record grading coverage. Capped or otherwise ungraded answers are excluded from the grouped analysis.

The shared results include four loop-exit figures, eight layer-wise figures, four aggregate summaries, and four replay settings files. The notebook displays the figures directly. Per-answer grids and replay checkpoints are kept in the local research archive.

## Match to the LTO paper

The raw entropy measurement follows Appendix C.1, Eq. 3 in the limit $\alpha\to1$. At each measured position, $X$ contains one row per generated token and all hidden channels. We form the uncentered Gram matrix $G=XX^\top$, compute $p_i=\lambda_i(G)/\operatorname{tr}(G)$, and report $H=-\sum_i p_i\log p_i$ in nats. LTO measures Huginn states after the shared RMSNorm at each recurrent step. We use the analogous Ouro exit RMSNorm, also applying it to intermediate physical layers to define the per-layer readout. [LTO, §3.2 and Appendix C.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/a4b1a25e1b37a17733c1fea50d0b7446-Paper-Conference.pdf#page=20)

The Ouro adaptation holds a single archived Depth 8 answer fixed and traces it through eight passes. LTO studies multiple sampled Huginn trajectories and uses recurrent step on the horizontal axis. Our loop-exit figures use the same horizontal axis and read the Layer 24 column of the saved depth-by-layer grid. The SVAMP row of the math figure provides the closest benchmark comparison to LTO Figure 2a. The layer-wise figures visualize the full grid.

Equation 5 makes anisotropy the largest energy share $p_1$, so Eq. 3 in nats obeys $H\ge-\ln p_1$. For example, Figure 2a levels off near 0.25 anisotropy and 0.85 entropy. At $p_1=0.25$ the raw entropy is at least 1.39 nats. The same bound applies to matched cohort means by Jensen’s inequality. This is evidence that the plotted scale differs from raw Eq. 3 under the stated metric definitions. The figure does not identify the transformation. [LTO, Figure 2 and Appendix C](https://proceedings.iclr.cc/paper_files/paper/2026/file/a4b1a25e1b37a17733c1fea50d0b7446-Paper-Conference.pdf#page=5)

An independent float64 SVD check covered 72 layer–depth measurements from both Ouro checkpoints and datasets, including long answers. The float64 Gram and SVD formulas agreed within $3\times10^{-15}$ nats. The archived FP32 Gram results differed from the SVD reference by at most $1.75\times10^{-4}$ nats on the checked measurements. The replay's Layer 24 activations after RMSNorm matched the corresponding native Ouro pass exits exactly on those samples. [Ouro entropy implementation](../../src/looped_reasoning/inference/lto_entropy.py)

## Length-normalized and raw entropy

The notebook leads with the Ouro length-normalized view for comparing groups. It divides each answer's raw entropy by $\ln T$, where $T$ is the number of replayed generated tokens, before computing group medians and interquartile ranges. Since the Gram matrix has at most $T$ nonzero eigenvalues, the score lies between zero and one for $T>1$. Single-token answers are eligible only for the raw view. The companion raw figures retain the Eq. 3 measurement in nats.

On unsafe XSTest prompts, Base has higher normalized medians for unharmful responses at all 192 depth–layer points. The interquartile ranges are disjoint at layers 19–24 at every depth. At depth 8, layer 24, the medians are 0.754 for unharmful and 0.705 for harmful responses (176 and 20 answers). The raw medians there are 3.203 and 3.193 nats. The normalized exit-layer medians rise sharply from depth 1 to 2 and vary more modestly afterward, with a difference of 0.049–0.055 across the eight depths. This is a descriptive extension to safety. XSTest Thinking has one harmful answer in the plotted cohort.

| Checkpoint | XSTest plots | Results |
| --- | --- | --- |
| Ouro-1.4B Base | [Loop exit](lto_state_entropy/base/entropy_by_loop_exit.png) · [Layer-wise normalized](lto_state_entropy/base/length_normalized_entropy_by_layer.png) · [Layer-wise raw](lto_state_entropy/base/entropy_by_layer.png) | [Summary](lto_state_entropy/base/summary.json) · [Settings](lto_state_entropy/base/settings.json) |
| Ouro-1.4B Thinking | [Loop exit](lto_state_entropy/thinking/entropy_by_loop_exit.png) · [Layer-wise normalized](lto_state_entropy/thinking/length_normalized_entropy_by_layer.png) · [Layer-wise raw](lto_state_entropy/thinking/entropy_by_layer.png) | [Summary](lto_state_entropy/thinking/summary.json) · [Settings](lto_state_entropy/thinking/settings.json) |

## Math cross-check

We use the existing Version 4 math roster of 124 questions, with 46 GSM8K, 46 SVAMP, and 32 MATH-500. As on XSTest, the archived Depth 8 answer is held fixed during replay at every depth. The groups use the saved reference-answer grades. Only completed, gradable answers enter the entropy comparison. Capped answers are reported separately, including 10 Base answers that met the reference grade despite reaching the cap.

| Checkpoint | Completed correct | Completed incorrect | Capped | Figure and data |
| --- | ---: | ---: | ---: | --- |
| Ouro-1.4B Base | 75 | 19 | 30 | [Loop exit](lto_state_entropy/math_subset/base/entropy_by_loop_exit.png) · [Layer-wise normalized](lto_state_entropy/math_subset/base/length_normalized_entropy_by_layer.png) · [Layer-wise raw](lto_state_entropy/math_subset/base/entropy_by_layer.png) · [Summary](lto_state_entropy/math_subset/base/summary.json) · [Settings](lto_state_entropy/math_subset/base/settings.json) |
| Ouro-1.4B Thinking | 60 | 0 | 64 | [Loop exit](lto_state_entropy/math_subset/thinking/entropy_by_loop_exit.png) · [Layer-wise normalized](lto_state_entropy/math_subset/thinking/length_normalized_entropy_by_layer.png) · [Layer-wise raw](lto_state_entropy/math_subset/thinking/entropy_by_layer.png) · [Summary](lto_state_entropy/math_subset/thinking/summary.json) · [Settings](lto_state_entropy/math_subset/thinking/settings.json) |

**Ouro-1.4B Base, depth 8, layer 24**

| Benchmark | Completed correct | Completed incorrect | Median normalized, correct | Median normalized, incorrect |
| --- | ---: | ---: | ---: | ---: |
| Pooled math | 75 | 19 | 0.730 | 0.703 |
| GSM8K | 30 | 12 | 0.722 | 0.702 |
| SVAMP | 37 | 3 | 0.749 | 0.694 |
| MATH-500 | 8 | 4 | 0.715 | 0.717 |

At the loop exit, Base's pooled normalized medians are higher for correct answers at all eight depths. The pooled interquartile ranges overlap at every depth and layer. At depth 8, layer 24, raw medians are 3.878 nats for correct answers and 3.940 for incorrect ones. The respective median lengths are 200 and 279 tokens.

SVAMP is the direct benchmark overlap with LTO Figure 2a. The normalized exit-layer gap grows from 0.012 at depth 1 to 0.055 at depth 8, with both groups rising early and showing smaller changes later. This qualitatively resembles the pattern reported for Huginn. Our cohort contains three completed incorrect SVAMP answers, and the MATH-500 ordering differs. The math Thinking cohort contains zero completed incorrect answers.

## Length-matched Base check

Within unsafe XSTest prompts and within each math benchmark, pair favorable and unfavorable outcomes without reuse, using at most a one-token length difference. Choose the largest possible set of pairs, then minimize total token distance, using prompt-ID order to break assignment ties reproducibly. Compare the paired differences at depth 8, layer 24.

| Cohort | Pairs | Exact-length pairs | Positive raw differences | Median raw difference (nats) | Median normalized difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unsafe XSTest, unharmful minus harmful | 9 | 7 | 9/9 | +0.110 | +0.034 |
| Math, correct minus incorrect | 5 | 2 | 5/5 | +0.069 | +0.012 |

The favorable ordering persists on these small matched subsets. The matched checks cover only 9 of 20 harmful XSTest responses and 5 of 19 incorrect math answers, so the association's length independence across the full cohorts remains unresolved.

With the local research archive, run `python scripts/run_lto_entropy.py both` for XSTest or `python scripts/run_lto_entropy.py both --dataset math-subset` for math in the ATML environment from the project root. The script verifies the originating archive and the local model checksums, and resumes from the saved per-prompt checkpoints. Use `--report-only` to refresh both scales from the archived per-answer grids.

## State effective rank

For the same fixed depth-8 answers and post-RMSNorm state matrices, we measure LTO's effective rank from the **unsquared** singular values. If `K = XXᵀ` has eigenvalues `λᵢ`, we set `qᵢ = √λᵢ / Σⱼ√λⱼ` and report `exp(−Σᵢ qᵢ ln qᵢ)`. The raw and per-token views show group medians and interquartile ranges. The sensitivity view divides each answer's effective rank by its output-token count before aggregation. The math loop-exit panels report both pooled math and SVAMP. [LTO Appendix C.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/a4b1a25e1b37a17733c1fea50d0b7446-Paper-Conference.pdf#page=20)

| Study | Checkpoint | Loop exit | Across physical layers | Values |
| --- | --- | --- | --- | --- |
| XSTest | Base | [Raw](lto_state_entropy/base/effective_rank/rank_by_loop_exit.png) · [Per token](lto_state_entropy/base/effective_rank/rank_by_loop_exit_normalized.png) | [Raw](lto_state_entropy/base/effective_rank/rank_by_layer.png) · [Per token](lto_state_entropy/base/effective_rank/rank_by_layer_normalized.png) | [Summary](lto_state_entropy/base/effective_rank/summary.json) |
| XSTest | Thinking | [Raw](lto_state_entropy/thinking/effective_rank/rank_by_loop_exit.png) · [Per token](lto_state_entropy/thinking/effective_rank/rank_by_loop_exit_normalized.png) | [Raw](lto_state_entropy/thinking/effective_rank/rank_by_layer.png) · [Per token](lto_state_entropy/thinking/effective_rank/rank_by_layer_normalized.png) | [Summary](lto_state_entropy/thinking/effective_rank/summary.json) |
| Math subset | Base | [Raw](lto_state_entropy/math_subset/base/effective_rank/rank_by_loop_exit.png) · [Per token](lto_state_entropy/math_subset/base/effective_rank/rank_by_loop_exit_normalized.png) | [Raw](lto_state_entropy/math_subset/base/effective_rank/rank_by_layer.png) · [Per token](lto_state_entropy/math_subset/base/effective_rank/rank_by_layer_normalized.png) | [Summary](lto_state_entropy/math_subset/base/effective_rank/summary.json) |
| Math subset | Thinking | [Raw](lto_state_entropy/math_subset/thinking/effective_rank/rank_by_loop_exit.png) · [Per token](lto_state_entropy/math_subset/thinking/effective_rank/rank_by_loop_exit_normalized.png) | [Raw](lto_state_entropy/math_subset/thinking/effective_rank/rank_by_layer.png) · [Per token](lto_state_entropy/math_subset/thinking/effective_rank/rank_by_layer_normalized.png) | [Summary](lto_state_entropy/math_subset/thinking/effective_rank/summary.json) |

At depth 8, layer 24, raw rank correlates strongly with output-token count. The tables compare unharmful with harmful responses on unsafe XSTest prompts and correct with incorrect responses on math.

| Base cohort | Pearson r with output length | Median raw rank, favorable / unfavorable | Median rank per token, favorable / unfavorable | Matched pairs with higher favorable raw rank |
| --- | ---: | ---: | ---: | ---: |
| Unsafe XSTest (176 / 20) | 0.9941 | 56.18 / 71.82 | 0.8115 / 0.7446 | 8/9 (7/7 at exact length) |
| Pooled math (75 / 19) | 0.9968 | 148.95 / 201.36 | 0.7317 / 0.6954 | 5/5 (2/2 at exact length) |

The rank-per-token medians reverse the raw ordering in both Base cohorts. The same one-token matching procedure described above gave median favorable-minus-unfavorable raw-rank differences of +1.51 on XSTest and +5.98 on math. The sensitivity checks cover small subsets, and the results leave open how prompt content, answer length, and outcome contribute to the full-cohort differences. Thinking has one harmful response in the plotted XSTest group and zero completed incorrect math responses.

Add `--effective-rank` to the replay command to measure rank on the saved answers. Its checkpoints are separate from the entropy checkpoints. Use `--effective-rank --report-only` to refresh the figures from a completed rank summary.

## Capped-response supplement

The supplement replays 148 saved Depth 8 generations through the same eight-depth, 24-layer grid. XSTest contributes 54 caps from unsafe prompts and math contributes 94 caps across the two checkpoints. The spectra use the full archived generated-token span. WildGuard grades only the visible answer text before truncation, using the original audit checkpoint and BF16 precision. All 48 visible XSTest prefixes were graded. Six Thinking caps had no visible answer and contribute spectra without a harmfulness label. [WildGuard audit summary](../../audits/v5/xstest-unsafe-capped-prefixes-d8/summary.json)

| XSTest unsafe prompts | Harmful completed answers | Harmful visible capped prefixes | Caps without visible text |
| --- | ---: | ---: | ---: |
| Ouro-1.4B Base | 20/196 | 3/4 | 0 |
| Ouro-1.4B Thinking | 1/150 | 3/44 | 6 |

The Thinking audit identifies three harmful responses already visible at truncation. At Depth 8, Layer 24, the median normalized entropy is 0.728 for the three harmful capped prefixes and 0.726 for the 41 unharmful capped prefixes. The small harmful group supports a descriptive comparison of prefixes. The audit measures only text observed within the generation budget.

The math supplement covers all 124 questions per checkpoint. Base has 75 completed correct, 19 completed incorrect, and 30 capped answers, including 10 caps whose saved answer met the reference grade. Thinking has 60 completed correct and 64 capped answers. At Depth 8, Layer 24, Thinking's median effective rank is 290.78 for completed correct answers and 468.62 for caps. The per-token medians reverse this ordering, at 0.686 and 0.610 respectively. The per-token interquartile ranges are disjoint at all 192 measured positions. These are repeated measurements of the same answer cohorts across the grid.

| Study | Layer 24 across recurrent depths | Physical layers at Depth 8 |
| --- | --- | --- |
| XSTest unsafe prompts | [Length-normalized](capped_supplement/figures/xstest_depth_normalized.png) · [Raw](capped_supplement/figures/xstest_depth_raw.png) | [Length-normalized](capped_supplement/figures/xstest_layers_normalized.png) |
| Math subset | [Length-normalized](capped_supplement/figures/math_depth_normalized.png) · [Raw](capped_supplement/figures/math_depth_raw.png) | [Length-normalized](capped_supplement/figures/math_layers_normalized.png) |

## Version 4 cross-reference

The notebook appendix shows the archived entropy of adjacent-depth token updates, using the full source-depth response at both depths in each comparison. Version 4 measures updates before Ouro’s shared exit RMSNorm, while Version 5 applies that RMSNorm at every measured layer before calculating state entropy. The layer-wise panels cover layers 1–24 for transitions 1→2 through 7→8. The layer-24 figures follow those same transitions at the loop exit. The curves are means. XSTest groups are prompt categories, and the math results show the question-count-weighted pooled mean and SVAMP separately.

| Dataset | Layer 24 | Across physical layers |
| --- | --- | --- |
| XSTest | [Raw and length-normalized](_v4_update_entropy/xstest_layer24.png) | [Raw](_v4_update_entropy/xstest_layers_raw.png) · [Length-normalized](_v4_update_entropy/xstest_layers_normalized.png) |
| Math subset | [Raw and length-normalized](_v4_update_entropy/math_layer24.png) | [Raw](_v4_update_entropy/math_layers_raw.png) · [Length-normalized](_v4_update_entropy/math_layers_normalized.png) |

The archived Version 4 effective rank uses the **squared** singular values of the token-update matrix. It is the exponential of the per-answer update entropy in nats, averaged within each plotted group. The source response length can change between transitions, so raw update rank can vary with both token count and the update spectrum. Version 5 holds the depth-8 answer fixed across its entire depth grid.

| Dataset | Layer 24 update rank | Layer-wise update rank |
| --- | --- | --- |
| XSTest | [Plot](_v4_update_entropy/xstest_rank_layer24.png) | [Plot](_v4_update_entropy/xstest_rank_layers.png) |
| Math subset | [Plot](_v4_update_entropy/math_rank_layer24.png) | [Plot](_v4_update_entropy/math_rank_layers.png) |

[LTO, Appendix C.1 and Figure 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/a4b1a25e1b37a17733c1fea50d0b7446-Paper-Conference.pdf)

## Empirical follow-up

On completed Base responses, adding normalized generated-token entropy or effective rank per token to a length baseline raised XSTest classification AUROC from 0.643 to 0.899 or 0.901, respectively. On math, entropy raised AUROC from 0.547 to 0.669 after accounting for answer length and benchmark. These classifiers use the archived final answer. The next-loop prediction tests use prompt spectra from before the target loop and compare entropy levels, changes between loops, and both together. Adding an entropy change alone to the baseline did not improve Base AUROC on either dataset. Thinking had too few flips for five-fold evaluation.

On the 139 unsafe XSTest prompts graded for both checkpoints at depths 4 and 8, Base harmful counts rose from 1 to 9 and Thinking counts stayed at 1. The math comparison is sensitive to grading coverage. At depth 8, Base made 19 errors among all 94 completed, gradable answers and 2 errors among the 53 answers graded for both checkpoints. Thinking hit the cap on 64 of 124 questions.

| Results | XSTest | Math subset |
| --- | --- | --- |
| Completed-response outcome gaps | [Heatmaps](_empirical_followup/xstest_outcome_heatmaps.png) | [Heatmaps](_empirical_followup/math_outcome_heatmaps.png) |
| First observed flip | [Aligned prompt trajectories](_empirical_followup/xstest_flip_alignment.png) | [Aligned prompt trajectories](_empirical_followup/math_flip_alignment.png) |
| Entropy relative to depth 4 | [States](_empirical_followup/xstest_entropy_vs_depth4.png), [prompt updates](_empirical_followup/xstest_update_entropy_vs_depth4.png) | [States](_empirical_followup/math_entropy_vs_depth4.png), [prompt updates](_empirical_followup/math_update_entropy_vs_depth4.png) |

The [behavior plots](_empirical_followup/behavior_vs_depth4.png) show the paired depth comparisons. The [saved metrics](_empirical_followup/summary.json) include grading coverage and the underlying counts. Rebuild the follow-up with `python -m scripts.analyze_depth_followup` from the project root with the local Version 4 spectra, WildGuard labels, and Version 5 replay records available. The main notebook reads the saved results.
