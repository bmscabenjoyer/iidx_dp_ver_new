# DP12 difficulty improvements after Run 12

**Keep 30k A2 as the experimental baseline. Test encoder diversity first.**
Averaging existing 10k and 30k predictions lowered train out-of-fold (OOF) MAE.
The next question is whether three independently trained 30k encoders can capture
that benefit at the current three-model prediction budget.

## Baseline

[Run 12](EXPERIMENTS.md#run-12-oof-audit) used one frozen H3 + DP Fusion backbone
(seed 42, best checkpoint at step 26,000 of 30,000). Seeds 42, 43 and 44 varied
the downstream training only. The [system design](DIFFICULTY_SYSTEM.md) describes
several variants. The active A2 path is:

1. Segment the chart and split active atomic units into sub-units of at most 2.5 s.
2. Pool frozen per-hand embeddings and select the 40 base physical features.
   [A2](../iidx_dp/difficulty_schema.py) symmetrizes the hand inputs and disables stamina.
3. The [local scorer](../iidx_dp/difficulty_model.py) combines each sub-unit with
   its immediate neighbors inside the same segment and predicts common difficulty $d_t$.
4. The [simulator](../iidx_dp/gauge_sim.py) uses a shared skill-response slope,
   judged counts and HCN exposure to solve for critical skill per gauge.
   HC anchors the scale. EC, EXH and NC/Zasa have separate calibration.

The primary metric is the arithmetic mean of EC, HC and EXH MAEs in their
original rating units. Report Zasa separately. The 30k mean across individual
training seeds was **0.8613**. Averaging predictions before scoring gave **0.8019**
on train OOF. The historical **0.7230** on 128 validation charts used 15 models
and a different population. Use the OOF figure for three-model comparisons.

## What the errors suggest

The following diagnostics use the 491 train charts with all three Ereter labels.
Residuals are observed minus predicted ratings. Positive values mean the model
underestimated difficulty.

| Observation | Interpretation to test |
| --- | --- |
| All three residuals have the same sign on 64.0% of charts. Pearson correlations are 0.723 for EC/HC, 0.566 for EC/EXH and 0.862 for HC/EXH. | A shared source of error could affect multiple gauges. Correlation alone cannot locate it in the encoder, scorer or simulator. |
| Predicted gap standard deviation divided by observed gap standard deviation is 1.022 for HC−EC and 0.730 for EXH−HC. | Test whether a pattern-dependent response slope improves EXH−HC gap MAE. Matching the spread alone is insufficient. |
| The 26 labeled charts with a no-rest BPM jump have positive mean residuals for every gauge in every fold. Fold counts are 3, 8, 2, 3 and 10. | Test whether the timing and density of the landing after a change help explain the bias. Small fold counts limit precision. |

| Train cohort | Charts | EC mean residual | HC mean residual | EXH mean residual |
| --- | ---: | ---: | ---: | ---: |
| All labeled | 491 | +0.215 | +0.225 | +0.194 |
| Any `no_rest_bpm_jump > 0` | 26 | +1.341 | +1.381 | +1.024 |
| Remaining labeled charts | 465 | +0.152 | +0.160 | +0.148 |

The jump flag uses an absolute log BPM change of at least 0.25 with a preceding
note gap below 800 ms. It is a feature definition. No player judgments were observed.

## Proposed experiments in execution order

Run each change against A2 independently before combining successful variants.

| ID | Single change | Control and diagnostic |
| --- | --- | --- |
| E1 | Replicate the equal-weight 10k/30k blend on a predeclared additional song-group partition. | Compare all three one-for-one replacements with the same three 30k heads. Report the six-model blend separately. |
| E2 | Vary the frozen 30k backbone across seeds 42, 43 and 44. | Build the 3 × 3 backbone/head grid. Compare three distinct backbones with three heads on one backbone. Average over all six assignments of head seeds to distinct backbones to avoid cherry-picking. Report nine-model inference separately. |
| E3 | Add a fixed-weight raw Ereter MAE term to the standardized Huber objective. | Keep gap, Zasa and calibration terms unchanged. Check whether EC gains come at a cost to HC, EXH or rank correlation. |
| E4 | Add a bounded, regularized local deviation to the global IRT slope. | Initialize at the global slope and preserve scalar $d_t$. Check EXH−HC MAE, both individual MAEs and stability across seeds. |
| E5 | Reduce the maximum active sub-unit duration from 2.5 s to 1.0 s. | Preserve segment boundaries and recompute pooling from exact event bounds. Check short bursts, scratch streams and EXH. Test 0.5 s or dual resolution separately. |
| E6 | Fit a small regularized chart-level correction for no-rest BPM jumps. | Use jump magnitude, preceding gap and landing density. Apply zero correction outside the cohort. Report signed bias and MAE inside and outside the cohort. |

**Implementation constraints**

- E2 requires checkpoint-specific train calibrators and schema-v2 caches. Record
  segmentation changes too. A full pipeline swap can change segment boundaries.
- E4 changes $P(\mathrm{miss}) = \sigma(\alpha_t(d_t-s))$. Chart ratings alone
  weakly constrain $d_t$ and $\alpha_t$ jointly. Keep the slope positive and use
  the same response in the critical-skill solver and trajectory diagnostics.
- E5 changes the time span of the three-neighbor context and the simulator update
  frequency too. Verify judged totals, hold exposure, rests and half-open event
  boundaries before interpreting a gain as better peak detection.
- E6 must generate cross-fitted residuals **inside each outer training fold**.
  Fit the correction there and apply it once to the held-out outer fold.
  Keep chart-level information out of the reusable segment scorer.

Run 11 found no overall gain from stamina, sparse rescaling, 14 extra mechanical
inputs or two additive soflan penalties. Its stopping protocol differed from Run 12.
Defer encoder fine-tuning until the frozen controls establish a stronger baseline.

## Evaluation and adoption

- Use the Run 12 data fingerprint, grouped five-fold train CV, schema v2 and
  `--cv-protocol inner`. Select epochs inside the outer training fold and refit
  on that entire fold. Keep the 60-epoch schedule, batch size 64, patience 15
  and 16 bisection steps. Include a matched-optimizer-step control for training changes.
- Pair chart IDs, song groups, folds and at least three training seeds across arms.
  The current seed formula `100 * seed + fold` selects the same inner holdout
  per outer fold for all three seeds under modulo four. Report partition
  sensitivity separately from initialization variance.
- Report per-seed and ensemble results separately. Include per-gauge MAE and
  Spearman correlation, both gap MAEs, order violations, model count and paired
  song-group bootstrap intervals for the primary metric.
- Require reproducible gains at matched cost and review gauge regressions before
  adoption. Record outcomes, including rejections, in [the experiment log](EXPERIMENTS.md).
  Run 12 already used `val` for backbone comparison. Keep it out of tuning and
  keep `test` sealed.
