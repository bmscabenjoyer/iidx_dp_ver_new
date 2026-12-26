# Experiment Log

Record both **adopted** and **rejected** experiments concisely. Always separate metric types (loss, synthetic benchmark, rule-based label, CV MAE, human judgment) and never include `test` split numbers.

## Entry Template

- **ID / Branch:** `exp/<hypothesis>`
- **Date:** `YYYY-MM-DD`
- **Data / Fingerprint:** dataset name, split used, fingerprint prefix
- **Change & Hypothesis:** single controlled change and expected effect
- **Baseline:** matched-step control and seeds
- **Seeds:** list (minimum 3 for training changes)
- **Results:** separated by metric type
- **Decision:** adopted / rejected / inconclusive + reason

## Log

### Run 1: Stage 1 Masked Span Reconstruction (`1D CNN + Light Transformer`, `iidx_dp` Only)

- **ID / Branch:** `exp/cnn-transformer-mae`
- **Date:** `2026-12-23`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), trained on `train` (`iidx_dp` only, `1,730` charts), evaluated on `val` (`7,722` `iidx_dp` + `1,362` `bms_delta` 4-bar passages; `test` sealed)
- **Change & Hypothesis:** Pretrain a `2.34M`-param shared-stem canonical `10 ms → 80 ms` 1D CNN + 4-layer side-aware RoPE Transformer via zero-leakage pre-CNN span masking (`400–1,200 ms`, `35%` masked, `70%` joint / `30%` single-hand) for `10,000` steps (`batch_size=32`, `lr=3e-4`, FP16 AMP). Hypothesis: MAE pretraining improves one-hand and two-hand retrieval representations over both explicit descriptors (`B0`) and the untrained architecture (`B1`).
- **Baseline:**
  - `B0`: Explicit canonical one-hand (`31`-dim) and mirror-invariant two-hand (`69`-dim) descriptors (`train`-fitted z-score scalers)
  - `B1`: Untrained random-init `DPChartEncoder` (`seed 42`) evaluated under the identical multi-axis protocol
- **Seeds:** `42, 43, 44`
- **Results (strictly separated by evidence type):**
  - *Reconstruction loss (`train` / `val` MAE):* converged consistently across all 3 seeds (`train` `~1.30 → ~0.060`, `val_loss` `0.232 → best 0.1115–0.1238` at steps `4000–9500`, `end 0.1198–0.1340`).
  - *Tier 1 synthetic probes (coarse sanity suite: 9 one-hand + 5 two-hand single triplets, tempo-controlled):*
    - 1H `local_cnn`: `0.2222` (`B1`) → **`0.7778 ± 0.0907`** (margin `-0.0020 → +0.0746 ± 0.0281`); 1H `combined`: `0.8889` (`B0`/`B1`) → **`0.9630 ± 0.0524`** (2/3 seeds `9/9`).
    - 2H `local_cnn`: `1.0000` (`B1`, margin `+0.0107`) → **`1.0000 ± 0.0000`** (margin `+0.0481 ± 0.0276`); 2H `context_tr`: `0.6000` (`B1`) → **`0.8667 ± 0.0943`** (margin `-0.0065 → +0.0062 ± 0.0049`).
  - *Tier 2 real `val` proxy retrieval (`iidx_dp`, `7,686` tempo-controlled queries; note: original Run 1/2/3 numbers below used legacy `prefix-200` ☆10-only calibration and `~same_chart` negatives—see **Phase 1 Fixed-Eval Re-Evaluation** below for corrected numbers):*
    - 1H `local_cnn`: `R@1 0.3169 ± 0.0045`, `R@5 0.6470 ± 0.0050`, `MRR 0.4647 ± 0.0038` (vs. `B1` `0.2710 / 0.4057` and `B0` `0.1993 / 0.2946`).
    - 2H `local_cnn`: `R@1 0.3673 ± 0.0047`, `R@5 0.6970 ± 0.0055`, `MRR 0.5144 ± 0.0045` (vs. `B1` `0.2929 / 0.4285`).
    - 2H `context_tr`: **`R@1 0.3777 ± 0.0039`, `R@5 0.7013 ± 0.0074`, `MRR 0.5221 ± 0.0045`** (vs. `B1` `0.3316 / 0.4771` and `B0` `0.3123 / 0.4155`); `mirror_mean_cos = 1.0000` (structural invariance check by construction, not empirical evidence).
    - 2H `combined`: `R@1 0.3659 ± 0.0120`, `MRR 0.4758 ± 0.0126`.
  - *Tier 2 real `val` proxy retrieval (`bms_delta`, `1,316` queries, zero-shot OOD):*
    - 1H `local_cnn`: `R@1 0.6188 ± 0.0147`, `MRR 0.7373 ± 0.0086` (vs. `B1` `0.5874 / 0.7104`).
    - 2H `local_cnn`: `R@1 0.6672 ± 0.0134`, `MRR 0.7728 ± 0.0104` (vs. `B1` `0.6049 / 0.7218`).
    - 2H `context_tr`: `R@1 0.6614 ± 0.0081`, `MRR 0.7651 ± 0.0038` (flat vs. `B1` `0.6603 / 0.7691`).
  - *Tier 3 human judging:* Not yet run (queued next: blind A/B `Stage 1 MAE` vs. `B0`).
- **Key Takeaways:**
  - **Anisotropy / cosine scale mismatch:** Raw pooled MAE embeddings have narrow cosine spreads (`margin ~0.006–0.05`) compared to z-scored `explicit` descriptors (`margin ~0.36–0.46`), causing `combined` to be dominated by `explicit` and underperform `context_tr` alone on Tier 2 (`0.4758` vs. `0.5221` MRR). Fix candidates: train-fitted centering/whitening of learned axes before combining, and/or Stage 2 contrastive alignment.
  - **Stair direction & trill vs. jack:** Pure MAE `local_cnn` strongly captures holds, denim, scratch landings, tempo, and cross-hand sync, but is weaker on stair direction (`1/3`) and trill vs. jack (`1/3`) without `explicit` or contrastive supervision.
  - **OOD `bms_delta` context plateau:** `local_cnn` transfers strongly zero-shot to `bms_delta`, while `context_tr` is flat—motivating a controlled `+BMS δ` ablation (`Run 2`).
- **Decision:** **Adopted** onto `main` as the validated Stage 1 pretraining backbone across 3 seeds (`±0.004` std, beating both `B0` and `B1` on Tier 1 and Tier 2 `iidx_dp`). Follow-up ablations (`centering/whitening`, `+BMS δ`, Stage 2 contrastive, and Tier 3 blind A/B judging) will branch from `main`.

### Run 2: Controlled `+BMS δ` Source-Mix Ablation (`iidx_dp + bms_delta`)

- **ID / Branch:** `main` (`0cc03ef`, CLI-only ablation `--sources iidx_dp bms_delta`)
- **Date:** `2026-12-24`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), trained on `train` (`1,730` `iidx_dp` + `536` `bms_delta` = `2,266` charts, `23.7%` BMS), evaluated on `val` (`7,722` `iidx_dp` + `1,362` `bms_delta` passages; `test` sealed)
- **Change & Hypothesis:** Add strict `BMS δ` charts (`+536` train charts, unweighted uniform chart sampling) with all model/training hyperparameters matched to Run 1 (`10,000` steps, `batch_size=32`, `lr=3e-4`). Hypothesis: extra training diversity improves OOD `bms_delta` `context_tr` retrieval and/or regularizes `iidx_dp` representations without degrading IIDX hold/scratch features.
- **Baseline:** Run 1 (`--sources iidx_dp`, matched 10,000 steps, seeds `42, 43, 44`)
- **Seeds:** `42, 43, 44`
- **Results (strictly separated by evidence type):**
  - *Reconstruction loss:* `train` ended `0.0801–0.1070` (vs. Run 1 `0.0580–0.0629`); mixed `val_loss` best **`0.0774–0.1063`** vs. Run 1 **`0.1115–0.1238`**. *(Correction 2026-12-24: `pretrain.py` used unfiltered `corpus.chart_indices("val")` with fixed `base_seed=20240101` in both Run 1 and Run 2, so the two `val_loss` numbers were directly comparable on the same mixed `iidx_dp + bms_delta` crops and Run 2 achieved lower mixed reconstruction loss; side effect: `best.pt` selection depended on BMS crops, though Run 3 evaluated `latest.pt`. Rejection remains based on Tier 1 regressions, 3× Tier 2 cross-seed variance, and zero `bms_delta` retrieval gain.)*
  - *Tier 1 synthetic probes (coarse sanity suite: 9+5 single triplets; `-0.0741` = 2/27 flips, `-0.2000` = `2h_wide_spread_vs_narrow` `3/3 → 0/3`):*
    - 1H `local_cnn`: `0.7778 ± 0.0907` → **`0.7037 ± 0.0524`** (`-0.0741`, margin `+0.0746 → +0.0565`; hold CN/HCN margins dropped, fast scratch landing `3/3 → 2/3`, trill vs. jack `1/3 → 0/3`).
    - 2H `local_cnn`: `1.0000 ± 0.0000` → **`0.8000 ± 0.0000`** (`-0.2000`, margin `+0.0481 → +0.0303`; wide vs. narrow spread `3/3 → 0/3`).
    - 2H `context_tr`: `0.8667 ± 0.0943` → **`0.8000 ± 0.0000`** (`-0.0667`).
  - *Tier 2 real `val` proxy retrieval (`iidx_dp`, `7,686` queries):*
    - 1H `local_cnn`: `R@1 0.3102 ± 0.0114` (`-0.0067`), `MRR 0.4597 ± 0.0103` (`-0.0050`).
    - 2H `local_cnn`: `R@1 0.3632 ± 0.0160` (`-0.0041`), `MRR 0.5151 ± 0.0143` (`+0.0007`).
    - 2H `context_tr`: `R@1 0.3757 ± 0.0146` (`-0.0019`), `MRR 0.5216 ± 0.0152` (`-0.0005`).
    - Cross-seed std increased ~3× (`±0.004` → `±0.015`).
  - *Tier 2 real `val` proxy retrieval (`bms_delta`, `1,316` queries):*
    - 1H `local_cnn`: `R@1 0.6229 ± 0.0015` (`+0.0041`), `MRR 0.7389 ± 0.0027` (`+0.0016`).
    - 2H `local_cnn`: `R@1 0.6651 ± 0.0121` (`-0.0020`), `MRR 0.7721 ± 0.0090` (`-0.0007`).
    - 2H `context_tr`: `R@1 0.6608 ± 0.0213` (`-0.0005`), `MRR 0.7656 ± 0.0172` (`+0.0006`).
- **Key Takeaways:**
  - Unweighted `BMS δ` mixing diluted IIDX-specific hold (`HCN`/`CN`), scratch-landing, and two-hand spread representations (matching the prior BMS-skew lesson in [GOALS.md](GOALS.md)) and tripled cross-seed variance on `iidx_dp` `val` without improving `bms_delta` `val` retrieval over Run 1's zero-shot transfer.
- **Decision:** **Rejected** unweighted `+BMS δ` pretraining. Keep `--sources iidx_dp` (Run 1) as the default pretraining source mix.

### Run 3: Train-Fitted Multi-Axis Embedding Calibration (`raw` vs. `center` / `zscore` / `abtt` / `whitening` + Score Scaling)

- **ID / Branch:** `exp/axis-calibration` (offline evaluation on adopted Run 1 `latest.pt` checkpoints)
- **Date:** `2026-12-24`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), calibration fitted strictly on `train` (`iidx_dp`, `200` charts = `3,992` passages), evaluated on Tier 1 synthetic probes and Tier 2 `val` (`7,722` `iidx_dp` + `1,362` `bms_delta` passages; `test` sealed)
- **Change & Hypothesis:** Apply `train`-fitted post-processing (`center`, `zscore`, All-but-the-Top `abtt`, regularized ZCA `whitening`, with/without inverse-std cosine weight scaling) to raw pre-L2 `local_cnn` and `context_tr` passage embeddings. Hypothesis: removing MAE cone anisotropy restores learned-axis cosine dynamic range so `combined` (`local_cnn + context_tr + explicit`) beats individual axes instead of being drowned out by `explicit`.
- **Baseline:** `raw` (exact Run 1 baseline: L2-normalized learned axes + z-scored `explicit`) on matched checkpoints
- **Seeds:** `42, 43, 44`
- **Results (strictly separated by evidence type):**
  - *Geometry diagnostics (`train` off-diagonal pairwise cosine mean, seed 42):* `raw` `1H local_cnn` `0.9625`, `2H local_cnn` `0.9601`, `2H context_tr` `0.9432` → `center` `0.0633`, `0.0599`, `0.0798`.
  - *Tier 1 synthetic probes (tempo-controlled):*
    - `center`: `1H local_cnn` `0.7778 ± 0.0907 →` **`0.8148 ± 0.0524`** (margin `+0.0395 → +0.1104` on seed 42), `1H combined` `0.9630 ± 0.0524`, `2H local_cnn` `1.0000 ± 0.0000`, `2H combined` `0.8000 ± 0.0000`.
    - `abtt_k1` / `whiten_s0.1`: regressed Tier 1 (`1H combined` `0.9259`, `2H combined` `0.7333`) by removing/squashing the top tempo-carrying PC (`1h_tempo_8pct_vs_37pct` and `2h_tempo_8pct_vs_37pct` failed).
  - *Tier 2 real `val` proxy retrieval (`iidx_dp`, `7,686` queries):*
    - `raw`: 1H `combined` `MRR 0.3264 ± 0.0066`; 2H `combined` `R@1 0.3659 ± 0.0120`, `R@5 0.5988 ± 0.0139`, `MRR 0.4757 ± 0.0126`.
    - **`center`**: 1H `local_cnn` `MRR 0.4651 ± 0.0044`, 1H `combined` **`MRR 0.5207 ± 0.0131`** (`+0.1943`); 2H `local_cnn` `MRR 0.5150 ± 0.0050`, 2H `context_tr` `MRR 0.5252 ± 0.0027`, 2H `combined` **`R@1 0.5459 ± 0.0155`, `R@5 0.8243 ± 0.0138`, `MRR 0.6684 ± 0.0144`** (`+0.1927` over `raw` combined; `+0.1432` above `context_tr` alone); `mirror_mean_cos = 1.0000 ± 0.0000`.
    - `zscore`: regressed 2H `local_cnn` (`0.5141 → 0.4819`) by amplifying low-variance `|p1 - p2|` channels; 2H `combined` `MRR 0.6624 ± 0.0078`.
    - `whiten_s0.1`: improved single axes slightly (`1H local_cnn 0.4717`, `2H context_tr 0.5289`) and 1H `combined` (`0.5697`), but dropped 2H `combined` (`R@1 0.5034`, `MRR 0.6444`) and broke Tier 1 tempo probes.
    - `+scale` (inverse-std reweighting): flat on 2H (`center+scale` `0.6679` vs. `center` `0.6684`) and hurt 1H (`0.4802` vs. `0.5207`) by upweighting weaker `explicit`.
  - *Tier 2 real `val` proxy retrieval (`bms_delta`, `1,316` queries, zero-shot OOD):*
    - 2H `combined`: `raw` `R@1 0.5985 / MRR 0.6887` → **`center` `R@1 0.7794 ± 0.0075 / MRR 0.8466 ± 0.0057`** (`+0.1579` MRR).
- **Key Takeaways:**
  - Simple `train`-fitted mean-centering (`center`, zero hyperparameters) removes MAE cone anisotropy without distorting tempo-carrying principal components or amplifying dead CNN channels, unlocking strong multi-axis synergy across both `iidx_dp` and OOD `bms_delta`.
- **Decision:** **Adopted** `train`-fitted mean-centering (`AxisCenterCalibrator`) onto `main` as the default calibration for learned retrieval axes; kept the full 14-variant ablation script archived on `exp/axis-calibration`.

### Run 4: Stage 2 Factorized Contrastive Alignment (`Choice B`, Self-Augmented InfoNCE + Gated 1H-Mirror Hinge)

- **ID / Branch:** `exp/stage2-contrastive` (`d552824`, archived off `main`)
- **Date:** `2026-12-24`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), trained on `train` (`iidx_dp` only, `1,730` charts), evaluated on Tier 1 synthetic probes and Tier 2 `val` (`7,722` `iidx_dp` + `1,362` `bms_delta` 4-bar passages; `test` sealed)
- **Change & Hypothesis:** Fine-tune the Run 1 Stage 1 checkpoints (`2,000` steps, `batch_size=32`, `backbone_lr=5e-5`, `head_lr=3e-4`, FP16 AMP) with three residual MLP projection heads (`1h_local`, `2h_local`, `2h_ctx`, initialized with Stage 1 `train` means), same-song-masked InfoNCE (`τ=0.07`, positives: `±0.5`-beat shift + `±8%` tempo + `8%` tap drop + `±12 ms` jitter; structural hard negatives: `tempo_warp_far`, asymmetry-gated `time_reverse`, `jackify`, `strip_holds`, `cross_hand_shift`), a `0.5`-weighted MAE anchor, and an asymmetry-gated soft hinge ranking loss (`margin=0.08`, `weight=0.25`, `onset_grid_mismatch >= 0.35`) for `1H-MIRROR` (`1↔7`) views. Hypothesis: factorized contrastive alignment sharpens structural discrimination (`stair direction`, `trill vs. jack`, `cross-hand sync`) while keeping `1H-MIRROR` in the same pattern family and improving Tier 2 retrieval over Run 3 (`center`).
- **Baseline:** Run 1 + Run 3 (`Stage 1 MAE` + `train`-fitted mean-centering `center`, seeds `42, 43, 44`)
- **Seeds:** `42, 43, 44` (initialized from matching Run 1 `latest.pt` checkpoints)
- **Results (strictly separated by evidence type):**
  - *Contrastive & auxiliary loss (`val` batches):* converged monotonically across all 3 seeds (`val_loss` `2.05–2.29` at step 250 → `0.400–0.608` at step 2000; `val_loss_flip` `0.12 → 0.023–0.047`; `val_acc_2h_ctx_hard` `0.77–0.86`; `val_acc_2h_ctx_flip` `0.81–0.89`; `val_loss_mae` `0.084–0.105`). Exact 1P↔2P mirror invariance preserved (`mirror_mean_cos = 1.0000`).
  - *Tier 1 synthetic probes (tempo-controlled):*
    - `1H local_cnn`: `0.8148 ± 0.0524` → **`0.5926 ± 0.1048`** (`-0.2222`; hold margins grew strongly to `+0.71`/`+0.96`, but `1h_denim_vs_wide_chord` fell to `0/3`, `1h_fast_landing_vs_bare_scratch` `1/3` with margin `-0.41`, `1h_trill_vs_jack` `1/3`).
    - `1H combined`: `0.9630 ± 0.0524` → **`0.9259 ± 0.1047`**.
    - `2H local_cnn`: `1.0000 ± 0.0000` → **`0.9333 ± 0.0943`**; `2H context_tr`: `0.8667 ± 0.0943` → **`0.8000 ± 0.0000`**; `2H combined`: `0.8000 ± 0.0000`.
  - *Tier 2 real `val` proxy retrieval (`iidx_dp`, `7,686` queries):*
    - `1H local_cnn` MRR: `0.4651 ± 0.0044` → **`0.2893 ± 0.0149`** (`-0.1758`); `1H combined` MRR: `0.5207 ± 0.0131` → **`0.3344 ± 0.0142`** (`-0.1863`).
    - `2H local_cnn` MRR: `0.5150 ± 0.0050` → **`0.2559 ± 0.0119`** (`-0.2591`); `2H context_tr` MRR: `0.5252 ± 0.0027` → **`0.2173 ± 0.0026`** (`-0.3079`).
    - `2H combined`: `R@1 0.5459 / R@5 0.8243 / MRR 0.6684` → **`R@1 0.2490 ± 0.0086 / R@5 0.4425 ± 0.0134 / MRR 0.3459 ± 0.0104`** (`-0.3225` MRR; below `explicit` alone `0.4155`).
  - *Tier 2 real `val` proxy retrieval (`bms_delta`, `1,316` queries, zero-shot OOD):*
    - `2H combined`: `R@1 0.7794 / MRR 0.8466` → **`R@1 0.4428 ± 0.0466 / MRR 0.5512 ± 0.0387`** (`-0.2954` MRR; below `explicit` alone `0.6261`).
  - *Geometry & backbone-vs-head diagnostics (`seed 42`, `val` only):*
    - On a 50-chart `iidx_dp` `val` slice (`2H combined` MRR): `Stage 1 + center` `0.9316` → `Stage 2 fine-tuned backbone (no heads)` `0.7080` → `Full Stage 2 (with heads)` `0.5886` (both backbone drift and MLP projection heads hurt retrieval).
    - On 58 `val` passages: `2H context_tr` effective rank collapsed (`15.3 → 6.1 / 384`); `positive` cosine rose (`+0.39 → +0.96`), while `tempo_1.38x` cosine *increased* (`-0.19 → +0.39` 1H, `+0.12 → +0.51` 2H), and `1H-MIRROR` (`0.66–0.74`) was pushed farther than `time_reverse` (`0.82–0.94`) and `jackify` (`0.86–0.92`).
- **Key Takeaways:**
  - Heavy self-positive augmentations (`±0.5` beat shift + `±8%` tempo + drop + jitter) combined with instance-discrimination InfoNCE induced a coarse lane-occupancy/hold shortcut that collapsed `context_tr` rank (`15.3 → 6.1`), weakened tempo selectivity, and overwrote Stage 1's cross-passage chart-style features.
  - Firing the `1H-MIRROR` hinge on 100% of batches while each structural hard negative appeared only ~20–25% of the time inverted the intended ordering (`1H-MIRROR` separated more strongly than `time_reverse` and `jackify`).
- **Decision:** **Rejected** self-augmented instance-discrimination Stage 2 contrastive alignment. Keep Run 1 + Run 3 (`Stage 1 MAE` + `train`-fitted mean-centering) on `main` and leave `exp/stage2-contrastive` archived. Run Tier 3 blind human A/B judging on the adopted `Run 3` baseline before considering any future metric-learning stage (which, if revisited, should freeze the backbone, use multi-passage/real positives, and rebalance negative frequencies).

### Run 3 Re-Evaluation (Phase 1 Fixed Eval Protocol: Full-`train` Calibration, Song-Aware Tier 2, `tempo_density` & `B1+center` Controls)

- **ID / Branch:** `chore/eval-methodology-fixes` (offline re-evaluation of adopted Run 1 `latest.pt` checkpoints; no retraining)
- **Date:** `2026-12-24`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), scalers & mean-centering fitted on **all `train` `iidx_dp` charts** (`1,730` charts = `35,628` passages across ☆10/11/12; replacing the prior biased `prefix-200` ☆10-only fit), evaluated on `val` (`7,686` `iidx_dp` queries with `5,438` having a same-song sibling in-window; `1,313` `bms_delta` queries with `443` having a sibling in-window; `test` sealed).
- **Change & Hypothesis:** Fix two evaluation methodology bugs without changing model weights: (1) fit `DescriptorScaler` and `AxisCenterCalibrator` on full `train` `iidx_dp` instead of the first 200 ☆10 charts, and (2) exclude same-song sibling charts (`song_group_id`) from Tier 2 negatives while adding an untuned 2-feature `tempo_density` baseline (`-10·|Δlog BPM| − ‖Δ(onset_nps_log, peak_1s_nps_log)‖`) and a matched `B1 untrained + center` control.
- **Seeds:** `42, 43, 44` (Run 1 / Run 3), `42` (`B1` untrained)
- **Results (strictly separated by evidence type):**
  - *Calibration-subset ablation on `seed 42` (`2H combined` song-aware MRR / `mrr_incl_siblings`):* `prefix200` (☆10 only) `0.7726 / 0.6904` → `strat200` `0.7728 / 0.6909` → `full_train` (`35,628` passages) `0.7723 / 0.6899` (`bms_delta`: `0.9107 → 0.9121 → 0.9118`). Removing the ☆10 prefix bias shifts MRR by `<0.002`.
  - *Tier 1 synthetic sanity suite (9 one-hand + 5 two-hand single triplets; full-`train` calibration):*
    - `B1 untrained + center`: `1H local_cnn` `0.3333` (margin `+0.0391`), `1H combined` `0.7778`, `2H context_tr` `0.6000`.
    - `Run 3 + center` (3-seed): `1H local_cnn` **`0.8148 ± 0.0524`** (margin `+0.2244 ± 0.0727`), `1H combined` **`0.9630 ± 0.0524`**, `2H local_cnn` `1.0000 ± 0.0000`, `2H context_tr` **`0.8000 ± 0.0000`**.
  - *Tier 2 real `val` proxy retrieval (song-aware `~same_song` MRR; legacy `mrr_incl_siblings` in parentheses):*

| Model / Calibration | `iidx_dp` 1H `local_cnn` | `iidx_dp` 1H `combined` | `iidx_dp` 2H `local_cnn` | `iidx_dp` 2H `context_tr` | `iidx_dp` 2H `combined` | `bms_delta` 2H `combined` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tempo_density` (2-feat) | — | `0.4055` (`0.3686`) | — | — | `0.4841` (`0.4542`) | `0.7680` (`0.7207`) |
| `B0 explicit` (full-train) | — | `0.3184` (`0.2957`) | — | — | `0.4474` (`0.4185`) | `0.6483` (`0.6295`) |
| `B1 untrained` (`raw`, s42) | `0.4873` (`0.4054`) | `0.3427` (`0.3164`) | `0.5153` (`0.4283`) | `0.5812` (`0.4769`) | `0.5033` (`0.4672`) | `0.7128` (`0.6891`) |
| `B1 untrained` (`center`, s42) | `0.5061` (`0.4203`) | **`0.5926`** (`0.5206`) | `0.5447` (`0.4499`) | `0.5888` (`0.4812`) | `0.7401` (`0.6343`) | **`0.9103`** (`0.8482`) |
| `Run 1` (`raw`, 3-seed) | `0.5622 ± .0042` | `0.3520 ± .0066` | `0.6146 ± .0076` | `0.6311 ± .0043` | `0.5138 ± .0119` | `0.7044 ± .0062` |
| `Run 3` (`center`, 3-seed) | **`0.5621 ± .0049`** (`0.4650`) | `0.5644 ± .0185` (`0.5099`) | **`0.6153 ± .0080`** (`0.5148`) | **`0.6348 ± .0025`** (`0.5253`) | **`0.7500 ± .0162`** (`0.6714`) | `0.9029 ± .0067` (`0.8537`) |

  - *Structural invariance check (not empirical evidence):* `mirror_mean_cos = 1.0000 ± 0.0000` by construction on all 2H axes.
- **Key Takeaways:**
  - **Calibration fix validated:** Switching from biased `prefix-200` (☆10-only) to full-`train` (`35,628` passages) shifts MRR by `<0.002`, confirming Run 3's centering gain was not a ☆10 artifact.
  - **Single learned axes & Tier 1 show genuine pretraining signal:** On `iidx_dp`, `Run 3` beats `B1+center`, `tempo_density`, and `B0` on every individual learned axis (`1H local_cnn` `+0.0560`, `2H local_cnn` `+0.0706`, `2H context_tr` `+0.0460` over `B1+center`), and cleanly beats `B1+center` on Tier 1 (`1H local_cnn` `0.8148` vs. `0.3333`).
  - **Critical Tier 2 proxy limitation uncovered:** Adding a matched `B1 untrained + center` control reveals that an untrained random-projection encoder combined with `explicit` reaches `0.7401` `iidx_dp` 2H `combined` MRR (within `0.010` of Run 3's `0.7500`) and *beats* Run 3 on `iidx_dp` 1H `combined` (`0.5926` vs. `0.5644`) and `bms_delta` 2H `combined` (`0.9103` vs. `0.9029`). Thus same-chart Tier 2 `combined` MRR heavily rewards random-projection chart fingerprinting and serves only as a regression floor—**Tier 3 blind human A/B judging (`Run 3` vs. `B0` and `B1+center`) is mandatory** before trusting retrieval quality or adding new metric-learning stages.
- **Decision:** Keep `Stage 1 MAE + full-train mean-centering` on `main` (replacing the biased `max_charts=200` default) and adopt the song-aware Tier 2 + `tempo_density` + `B1+center` evaluation protocol. Gate all future retrieval claims on Tier 3 blind human judging.

### H1/H2 single-hand MAE (2026-12-25, exp/hand-event-mae)

- Hypothesis: mixing timing reconstruction into placement training may improve
  physical-time sensitivity. H1 uses placement only. H2 assigns each crop
  placement or timing with equal probability. Both use the same 128-channel
  3/5/5 CNN and single-hand 16 s crops.
- Corpus: `v1_dp10_dp12_bms_ereter_20261223` SHA-256
  `22f5589bd12567251d6be4ca0d73d368f2f43f251d33ecd937ec37d297fe4fbe`.
  IIDX DP10–12 only, family-grouped train and fixed val (seed 20261225,
  64 crops per task). Test sealed. Reject tap/hold conflicts with counted retries.
- Completed remote comparison (archived at `4d469e4`): 10,000 steps each,
  AdamW at constant 0.0003, batch 32, seeds 42/43/44. All six final checkpoints
  reproduced the logged validation metrics on CPU within 0.000008 absolute error.

| Placement reconstruction (1,648 rows) | Key AP | Scratch AP | Exact chord | Loss |
| --- | ---: | ---: | ---: | ---: |
| H1, 10k steps | 0.4339 | 0.5933 | 15.15% | 1.1541 |
| H2, 10k steps | 0.4250 | 0.6088 | 13.33% | 1.1619 |
| H1, 5k steps (logged) | 0.4150 | 0.5955 | 13.33% | 1.1754 |

- Three-seed means. At equal steps, all seeds favor H1 on key AP and exact
  chords and H2 on scratch AP. H1 saw 320,000 placement crops per run; at
  similar placement exposure (H1 5k vs H2 10k), H2 led both AP metrics across
  seeds. Only 20 masked rows had hold context.
- Timing reconstruction: H2 vs uniform interpolation reduced MAE from 63.37
  to 58.52 ms (1,597 hidden events) and mean span KL from 0.05792 to 0.04632.
  On 423 irregular spans (gap range >0.01 ms), MAE fell from 89.16 to
  77.19 ms. H1 has no timing head.

#### Tier 1 single-hand synthetic check (2026-12-25)

Frozen H1 (placement) and H2 (placement or timing) after 10,000 steps
on IIDX DP10–12 train (`22f5589bd125…`), compared with random H0.
Each cell counts seeds (42, 43, 44) where the designated positive had higher
cosine similarity to the anchor than the negative. Inputs were raw synthetic
events, with mean and max concatenated over valid final CNN outputs, without
centering or descriptor fusion.

| One-hand probe | H0 | H1 | H2 |
| --- | ---: | ---: | ---: |
| Ascending vs descending stairs | 3 | 3 | 3 |
| Trill vs jack | 0 | 1 | 0 |
| Axis vs chord jack | 0 | 2 | 2 |
| Denim vs wide chord | 3 | 3 | 3 |
| Fast landing vs isolated scratch | 3 | 3 | 3 |
| CN vs taps | 0 | 0 | 0 |
| HCN vs CN | 0 | 0 | 0 |
| Tempo +8% vs +37% | 3 | 3 | 3 |
| Chord offset 10 ms vs 100 ms | 0 | 0 | 0 |
| **Total out of 27** | **12** | **15** | **14** |

First-block totals were 11/12/12 for H0/H1/H2. Mean-only final pooling
gave 13/14/14. The H1 lead depends on pooling. Both hold positives also
change lanes, limiting interpretation. No adoption decision or human
similarity claim follows from these nine probes.

### Run 8: Revised H2 vs. H3 Single-Hand Event MAE (`2-Layer Visible-Time Transformer`)

- **ID / Branch:** `exp/hand-event-mae` (submitted from archived `fcc9550`, rebased cleanly onto `main`)
- **Date:** `2026-12-26`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), IIDX DP10–12 `train` only (`1,730` charts), fixed `val` (`val_crops=256` per task = `6,317` placement rows + `2,734` timing spans / `6,514` hidden timing rows, plus dedicated `hold_val=64` crops = `218` hold rows: `131` hold-only + `87` hold+tap; `test` sealed).
- **Change & Hypothesis:** Fix four concrete defects diagnosed in Run 7 before adding Transformer context:
  1. Balance input projection column norms (`scratch` vs. `keys`/`holds`, previously `9.4×` at init / `5.5×` at 10k), compress holds from `9` to `5` valid channels/lane (removing `32/72` always-zero channels), and add a 2-layer GELU MLP for gap inputs + direct single-hand extraction (`5.3×` faster).
  2. Condition timing spans on visible anchor-to-anchor duration (`span_dur`, zero hidden-time leakage) and balance backbone gradients with `timing_weight=10.0` (previously `11–15×` placement-dominated) plus `500`-step linear warmup and cosine LR decay (`min_lr_ratio=0.05`).
  3. Compare revised `H2` (`272,393` params, 3/5/5 CNN) against **`H3`** (`537,697` params, adding two 4-head pre-LN Transformer blocks with relative order bias and visible-only continuous-time bias, `dropout=0.1`) at matched `10,000` steps (`batch_size=32`, `lr=3e-4`).
- **Baseline:** Revised `H2` (matched 10,000 steps, seeds `42, 43, 44`), uniform timing interpolation, and random controls `H0_CNN` / `H0_TR` (seeds `42, 43, 44`).
- **Seeds:** `42, 43, 44` (all six `latest.pt` checkpoints verified on CPU against logged GPU `val` metrics within `2.14e-7` `key_ap`, `3.73e-9` `timing_kl`, and `7.63e-6 ms` `timing_mae`).
- **Results (strictly separated by evidence type):**
  - *Placement reconstruction (`6,317` val rows + `218` dedicated `hold_val` rows, 3-seed means at step 10,000):*

| Variant | `key_ap` | `scratch_ap` | `exact` (`>=0`) | `exact_nonempty` | `top1_hit` | `place_loss` | `hold_val key_ap` (`n=218`) | `hold_tap top1` (`n=87`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `H2` v2 (CNN) | `0.4070 ± .0002` | `0.6085 ± .0016` | `12.94% ± .15%` | `32.93% ± .22%` | `40.36% ± .21%` | `1.1851 ± .0002` | `0.2692 ± .0157` | `42.53% ± 1.88%` |
| **`H3` (CNN+2L Tr)** | **`0.5175 ± .0021`** | **`0.6526 ± .0033`** | **`22.34% ± .36%`** | **`40.83% ± .19%`** | **`48.88% ± .11%`** | **`1.0648 ± .0028`** | **`0.3941 ± .0149`** | **`47.89% ± 2.36%`** |

  - *Timing reconstruction (`2,734` spans / `6,514` hidden events; `k=1`: `1,347` spans; irregular: `1,649` spans / `4,514` rows):*

| Variant | All `KL` | All `MAE (ms)` | `k=1` `KL` | `k=1` `MAE (ms)` | Irregular `KL` | Irregular `MAE (ms)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform baseline | `0.05844` | `70.32` | `0.03850` | `40.99` | `0.09689` | `101.47` |
| `H2` v2 (CNN) | `0.04179 ± .00023` | `59.90 ± .26` | `0.02858 ± .00043` | `36.98 ± .24` | `0.06657 ± .00042` | `80.89 ± .43` |
| **`H3` (CNN+2L Tr)** | **`0.03415 ± .00027`** | **`53.47 ± .32`** | **`0.02180 ± .00010`** | **`31.12 ± .18`** | **`0.05454 ± .00048`** | **`72.37 ± .49`** |

  - *Frozen synthetic probes (`best.pt`, `context` mean+max pooled, `train`-centered over `256` crops, 3 seeds; separate from reconstruction loss):*
    - 7 lane-deconfounded observation probes ([eval_hand_probes.py](../iidx_dp/eval_hand_probes.py)): `H0_CNN` `16/21`, `H0_TR` `16/21`, `H2` v2 `16/21`, `H3` `16/21`.
    - 9 legacy Tier 1 one-hand probes (`raw` / `centered`): `H0_CNN` `13/27` / `12/27`, `H0_TR` `14/27` / `12/27`, `H2` v2 `15/27` / `13/27`, `H3` `14/27` / `12/27`.
    - Per-probe centered margin shifts (`H0_TR → H3`): sequence/pattern structure improved substantially on `shifted_stair_vs_reordered` (`-0.340 → -0.078`), `1h_trill_vs_jack` (`-0.477 → -0.197`), `1h_axis_vs_chord_jack` (`-0.126 → -0.025`), and `1h_fast_landing_vs_bare_scratch` (`+0.173 → +0.265`), while same-lane hold margins shrank (`hold_cn_vs_tap` `+0.291 → +0.053`, `hold_hcn_vs_cn` `+0.365 → +0.034`) because holds are not supervised targets, and `tempo_8pct_vs_37pct` stayed narrow (`+0.025`) under rate-blind mean+max pooling.
  - *Human evaluation:* Not yet run.
- **Key Takeaways:**
  - All Run 7 engineering fixes landed cleanly: `scratch`/`keys`/`holds` input column norms stayed balanced (`1.43 / 1.19 / 1.04` on `H3 s42`), and `k=1` timing MAE reversed from Run 7's regression (`-7.9%` vs. uniform) to **`-9.8%` (`H2` v2)** and **`-24.1%` (`H3`)**.
  - Adding the 2-layer visible-time Transformer (`H3`) produced large, low-variance reconstruction gains across every metric vs. `H2` v2 (`key_ap +0.1105`, `exact +9.40%p`, `hold_val key_ap +0.1249`, `timing KL -18.3%`, `timing MAE -10.7%`; vs. uniform interpolation: `timing KL -41.6%`, `timing MAE -24.0%`).
  - Plain unmasked `mean_max` pooling still under-exposes H3's learned structure on frozen retrieval probes (bag-of-lanes residual dominance, missing event-rate readout, and unsupervised hold-kind attenuation).
- **Decision:** **Keep experimental** on `exp/hand-event-mae` (grid baseline on `main` unchanged). Next step is offline readout / `val` 1H retrieval diagnostics and blind A/B judging on frozen `H3` before deciding on hold auxiliary supervision or Stage 2 DP fusion.

#### Run 8 Offline Readout & Explicit Hold-Axis Evaluation (`H3` vs. `H0_TR`, 3 seeds, 2026-12-26)

- **Setup:** Reproducible full-`val` evaluation via `python -m iidx_dp.eval_hand_retrieval` (`allow_test=False`, positional `corpus.chart_indices("val")`, average tie-rank `1 + n_gt + 0.5 * n_eq` across all methods). Frozen Run 8 `H3` `best.pt` vs. matched random `H0_TR` (`--random-variant H3`, seeds `42, 43, 44`), calibrated strictly on `train` (`512` unmasked IIDX DP10–12 crops, `test` sealed), evaluated on 6 pattern probes (`Obs6`, excluding difficulty-only `HCN`-vs-`CN`) and **all `375` `iidx_dp` `val` charts** (`30,009` 4-bar 1H passages: `3,295` hold-bearing + `26,714` tap-only; **`29,907` eligible queries**: `3,285` hold + `26,622` no-hold; tempo-controlled `|Δlog BPM| <= 0.10`, song-aware negatives).
- **Controls & factorized 8-dim explicit hold-axis results (`iidx_dp/hand_readout.py`, `CN`/`HCN` merged, `BSS`/`MSS` junctions preserved, `w_hold = 0.25`, 3-seed mean ± std):**

| Model / Method | `w_hold` | `Obs6 (/18)` | `val` 1H All (`29,907`) MRR / R@1 | `val` 1H Hold (`3,285`) MRR / R@1 | `val` 1H No-Hold (`26,622`) MRR / R@1 |
| --- | ---: | :---: | :---: | :---: | :---: |
| `binary_hold_only` (1-bit tie-aware control) | — | — | `0.0051` / `0.0035` | `0.0376` / `0.0323` | `0.0011` / `0.0000` |
| `hold_axis_only` (8-dim explicit hold axis) | `1.00` | — | `0.0331` / `0.0241` | `0.2926` / `0.2198` | `0.0011` / `0.0000` |
| `H0_TR` `mid / ms_rate_resid` (`learned_only`) | `0.00` | — | `0.2464 ± .0038` / `0.1836` | `0.2802 ± .0045` / `0.2123` | `0.2422 ± .0039` / `0.1801` |
| `H0_TR` `mid / ms_rate_resid` (`factorized`) | `0.25` | `13/18` (`+0.137`) | `0.2531 ± .0036` / `0.1889` | `0.3437 ± .0007` / `0.2627` | `0.2419 ± .0040` / `0.1797` |
| `H0_TR` `ctx / mean_std_delta` (`learned_only`) | `0.00` | — | `0.2638 ± .0025` / `0.2009` | `0.2838 ± .0049` / `0.2138` | `0.2613 ± .0025` / `0.1994` |
| `H0_TR` `ctx / mean_std_delta` (`factorized`) | `0.25` | `14/18` (`+0.121`) | `0.2715 ± .0025` / `0.2073` | `0.3555 ± .0033` / `0.2732` | `0.2612 ± .0025` / `0.1992` |
| `H3` `mid / ms_rate_resid` (`learned_only`) | `0.00` | — | `0.3185 ± .0035` / `0.2538` | `0.3135 ± .0040` / `0.2456` | `0.3192 ± .0035` / `0.2549` |
| **`H3` `mid / ms_rate_resid` (`factorized`)** | **`0.25`** | **`14/18` (`+0.132`)** | **`0.3242 ± .0034` / `0.2586`** | **`0.3743 ± .0037` / `0.2955`** | **`0.3181 ± .0035` / `0.2541`** |
| `H3` `ctx / mean_std_delta` (`learned_only`) | `0.00` | — | `0.3223 ± .0038` / `0.2569` | `0.3008 ± .0055` / `0.2327` | `0.3249 ± .0037` / `0.2599` |
| **`H3` `ctx / mean_std_delta` (`factorized`)** | **`0.25`** | `13/18` (`+0.128`) | **`0.3293 ± .0035` / `0.2631`** | **`0.3742 ± .0045` / `0.2963`** | **`0.3238 ± .0035` / `0.2590`** |

- **Takeaways (evidence separated):**
  - Pretrained `H3` consistently outperforms matched random `H0_TR` on full-`val` 1H retrieval (`+0.0711` MRR / `+6.97%p` R@1 on `mid / ms_rate_resid`; `+0.0578` MRR / `+5.58%p` R@1 on `ctx / mean_std_delta`) with tight cross-seed std (`±0.0034–0.0035`).
  - Hold-query gains are genuinely complementary rather than a binary hold-presence shortcut: `binary_hold_only` scores `0.0376` hold MRR, `hold_axis_only` alone scores `0.2926`, `H3` `learned_only` scores `0.3008–0.3135`, and `factorized` reaches `0.3742–0.3743` (`+0.0608–0.0734` over `learned_only` and `+0.0816–0.0817` over `hold_axis_only`) with minimal tap-only drift (`-0.0011` MRR).
  - Because `H0_TR` still passes `13–14/18` on `Obs6` and reaches `0.3555` hold MRR with `factorized` readout, synthetic probes and same-chart `val` retrieval remain regression/diagnostic floors—not proof of perceptual superiority. **Next required gate:** Tier 3 blind human A/B judging on real `val` 1H passages (`H3 + hold axis` vs. adopted `Run 3` grid 1H) before deciding on Stage 2 DP fusion or `main` adoption.

#### Tier 3 Blind 1H SVG A/B Judging (`Run 8 H3 + hold axis` vs. `Run 3 grid 1H`, single evaluator, 2026-12-26)

- **Packet:** `runs/tier3_val_run8_h3_vs_run3_1h/` (`40` unique-song `iidx_dp` `val` queries stratified across `14` hold-bearing + `26` tap-only and `DP10=14 / DP11=13 / DP12=13`; `test` sealed). Shared candidate pool: `28,820` 1H 4-bar passages (`min_hand_events=12`, tempo-matched `|Δlog BPM| <= 0.10`, cross-song top-1 agreement `23/28,816 = 0.08%`). Rendered as blind 8-lane canonical 1H strips on a fixed **physical `ms` vertical axis** (`80 px/s`, bottom-aligned at `start_ms`, zero chart/side/system metadata).
- **Systems:** **A** = `run8_h3_mid_hold_s42` (`H3` `seed42 best.pt`, `mid / ms_rate_resid`, `w_hold=0.25`, train-only `512` crops); **B** = `run3_grid_1h_combined_s42` (adopted `Run 3` `DPChartEncoder` `seed42 latest.pt`, `0.35 local_cnn` full-train centered + `0.20 explicit` 1H).
- **Outcome (`40/40` answered; single evaluator's play-feel — not universal difficulty/similarity):**

| Slice | Items | **A (`H3+hold`) Wins** | B (`Run 3 1H`) Wins | Ties | Neither | A Decisive Rate | Two-Sided Sign Test `p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All** | **40** | **37** | **2** | 0 | 1 | **94.9%** | **`2.84e-9`** |
| **Hold** | 14 | **13** | 0 | 0 | 1 | **100.0%** | `0.0002` |
| **No-Hold** | 26 | **24** | 2 | 0 | 0 | **92.3%** | `1.05e-5` |
| DP10 / DP11 / DP12 | 14 / 13 / 13 | 13 / 12 / 12 | 1 / 1 / 0 | 0 | 0 / 0 / 1 | 92.9% / 92.3% / 100.0% | `<= 0.0034` |

- **Diagnostics & Caveats:**
  - Position balance matched true randomization (`right 23 / left 16 / neither 1` vs. true A assignment `right 21 / left 19`).
  - Candidate audit revealed why `Run 3 grid 1H` lost decisively: its `10 ms` grid `rhythm` channels caused strong BPM lock-in (`32/40` candidates within `±0.5 BPM` of query vs. `1/40` for `H3`), leading to large density mismatch (`event-count MAE 11.85` vs. `4.55` for `H3`) and missed holds (`3/14` vs. `14/14`).
  - Note: Because `Run 3 grid 1H` was weakened by BPM-channel lock-in, this win validates `H3 + hold axis` over the adopted 1H grid baseline for this evaluator, while isolating Stage 1 MAE pretraining vs. readout (`H3` vs. `H0_TR`) remains an optional future sanity check.
- **Decision:** Proceed to **Stage 2 Event-Based Two-Hand DP Fusion** on a new branch `exp/dp-event-fusion` (frozen `H3` + Dual-Stream Interleaved continuous-`ms` 2H Fusion Transformer, verified across 3 seeds before any joint fine-tuning or `main` adoption).

### Run 9 — Stage 2 Event-Based Two-Hand DP Fusion (`exp/dp-event-fusion` @ `a332c46`, 2026-12-26)

- **Hypothesis:** Adding a swap-equivariant Dual-Stream Interleaved continuous-`ms` 2H Fusion Transformer (`3L / 6H`, `d_model=192`, `1,019,091` trainable params) with opposite-hand instantaneous hold occupancy and multi-scale `18 / 50 / 250 ms` cross-hand attention over **frozen Stage 1 `H3`** (`537,697` params) will (1) beat frozen `H3` alone on `val` placement, cross-hand hold, async (`>18 ms`), and cross-hand physical timing reconstruction (Gate 1), and (2) beat `H3`-only symmetric 2H, `H3 + explicit`, and matched untrained random-DP controls on full-`val` 2H retrieval with exact `1P↔2P` mirror invariance (Gate 2).
- **Setup:** Corpus `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`, IIDX DP10–12 `train`/`val` only, `test` sealed); 3 paired seeds (`42, 43, 44` paired with Run 8 `H3 best.pt` seeds `42, 43, 44`); `10,000` steps, `batch_size=32`, AdamW `lr=3e-4` (warmup `500` + cosine `min_lr_ratio=0.05`), `timing_weight=10.0`, `dropout=0.1`; fixed `val` masks (`DP_VAL_SEED=20261226`: `256` crops/task, `64` hold crops, `64` async crops/task). Output checkpoints saved under `runs/azure_run9_dp_fusion/seed{42,43,44}/named-outputs/run_dir/` (best steps: `10000 / 10000 / 9500`; `seed42 best.pt` CPU parity verified: `val_objective 0.6454`).
- **Gate 1 — Reconstruction on fixed `val` masks (3-seed mean ± std; Stage 2 `best.pt` vs. Frozen `H3` alone on identical target hands):**

| Metric | Frozen `H3` alone | **Stage 2 DP (`best.pt`)** | Delta (`best - H3`) |
| --- | ---: | ---: | ---: |
| `val` `key_ap` | `0.5350 ± .0018` | **`0.5586 ± .0052`** | **`+0.0236`** |
| `val` `scratch_ap` | `0.6340 ± .0004` | **`0.7095 ± .0209`** | **`+0.0755`** |
| `val` `exact` | `23.24% ± .37%` | **`26.04% ± .63%`** | **`+2.80%p`** |
| `val` `place_loss` | `1.0297 ± .0024` | **`0.9927 ± .0072`** | **`-0.0370`** |
| `hold_val` `with_hold key_ap` | `0.4193 ± .0340` | **`0.4598 ± .0247`** | **`+0.0405`** |
| `hold_val` `with_opp_hold key_ap` | `0.5190 ± .0121` | **`0.5541 ± .0071`** | **`+0.0351`** |
| `async_val` `key_ap` / `exact` | `0.4935` / `17.95%` | **`0.5239`** / **`21.08%`** | **`+0.0304`** / **`+3.13%p`** |
| `timing` `KL` / `MAE (ms)` (uniform `65.45`) | `0.0336` / `50.33` | **`0.0310`** / **`48.22`** | **`-0.0025`** / **`-2.11 ms`** |
| `timing_k1` `KL` / `MAE (ms)` | `0.0230` / `33.11` | **`0.0204`** / **`30.58`** | **`-0.0026`** / **`-2.53 ms`** |
| `irregular` `KL` / `MAE (ms)` | `0.0569` / `70.38` | **`0.0526`** / **`67.44`** | **`-0.0043`** / **`-2.94 ms`** |
| `async_val` `timing MAE (ms)` | `55.46 ± 1.04` | **`52.80 ± 1.34`** | **`-2.66 ms`** |

- **Gate 2 — Controlled 2H Probes (`iidx_dp.eval_dp_probes`) & Full-`val` 2H Retrieval (`iidx_dp.eval_dp_retrieval`, 3 seeds `42/43/44`):**
  - *Scope:* All `375` `iidx_dp` `val` charts (`14,969` 4-bar 2H passages = `2,265` hold + `12,704` no-hold, `14,799` async; **`14,918` eligible queries** = `2,259` hold + `12,659` no-hold, `14,748` async; tempo-controlled `|Δlog BPM| <= 0.10`, song-aware negatives, average tie rank, train-only `512`-crop calibration, `test` sealed).
  - *Exact single-pass mirror invariance:* `mirror_min_cos = 1.000000` on every axis (`hand_pattern`, `dp_coord`, `dp_explicit`, `factorized`) across all 3 seeds.

| Model / Method (3 seeds) | `DPProbes5` | All (`14,918`) MRR / R@1 | Hold (`2,259`) MRR / R@1 | No-Hold (`12,659`) MRR / R@1 | Async (`14,748`) MRR |
| --- | :---: | :---: | :---: | :---: | ---: |
| `dp_explicit_only` (24-dim event-native, no BPM) | `12/15` (`+0.608`) | `0.2725` / `0.1925` | `0.4550` / `0.3612` | `0.2400` / `0.1623` | `0.2690` |
| `hand_only` (Stage 1 `H3` symmetric 2H) | `8/15` (`+0.072`) | `0.4591 ± .0072` / `0.3803` | `0.4696 ± .0096` / `0.3903` | `0.4572 ± .0070` / `0.3785` | `0.4573` |
| `hand_plus_explicit` (`H3 + 24d`, no Stage 2) | — | `0.4622 ± .0065` / `0.3836` | `0.5624 ± .0051` / `0.4804` | `0.4443 ± .0068` / `0.3664` | `0.4606` |
| Random 2H (`mid`) `dp_coord_only` | `8/15` (`+0.060`) | `0.4354 ± .0025` / `0.3611` | `0.4192 ± .0022` / `0.3431` | `0.4383 ± .0033` / `0.3643` | `0.4336` |
| Random 2H (`mid`) `factorized` | `15/15` (`+0.202`) | `0.4844 ± .0050` / `0.4051` | `0.5689 ± .0019` / `0.4837` | `0.4694 ± .0056` / `0.3910` | `0.4829` |
| Stage 2 (`mid`) `dp_coord_only` | `9/15` (`+0.025`) | `0.4565 ± .0037` / `0.3808` | `0.4400 ± .0063` / `0.3597` | `0.4594 ± .0036` / `0.3845` | `0.4547` |
| Stage 2 (`mid`) `factorized` | `15/15` (`+0.190`) | `0.5006 ± .0039` / `0.4234` | `0.5818 ± .0044` / `0.4987` | `0.4861 ± .0039` / `0.4100` | `0.4992` |
| **Stage 2 (`final`) `dp_coord_only`** | **`9/15` (`+0.031`)** | **`0.4583 ± .0015` / `0.3824`** | **`0.4401 ± .0023` / `0.3631`** | **`0.4615 ± .0016` / `0.3858`** | **`0.4564`** |
| **Stage 2 (`final`) `factorized`** | **`15/15` (`+0.192`)** | **`0.5022 ± .0029` / `0.4243`** | **`0.5828 ± .0015` / `0.4990`** | **`0.4879 ± .0033` / `0.4109`** | **`0.5008`** |

- **Takeaways & Decision:**
  - **Gate 1 & Gate 2 passed cleanly across 3 seeds:** Trained Stage 2 `DPFusionModel` (`final`) beat frozen `H3` on every reconstruction metric (notably `scratch_ap +0.0755`, `hold_val with_hold +0.0405`, `with_opp_hold +0.0351`, `async_val +0.0304`, `timing MAE -2.11 to -2.94 ms`), improved `dp_coord_only` retrieval by `+0.0229` MRR over random-2H (`0.4354 → 0.4583`), and lifted `factorized` 2H retrieval to **`0.5022 ± .0029`** (`+0.0431` over `hand_only`, `+0.0400` over `hand_plus_explicit`, `+0.0178` over random-DP `factorized`, with `15/15` on `DPProbes5` and exact `1.0000` mirror invariance).
  - **Qualitative visual inspection (non-test only, gitignored):** Built a 10-category `val` physical-`ms` Top-5 NN gallery (`runs/nn_preview_run9_dp_2h/nn_gallery.html`) comparing `Stage 2` vs. `Run 3` grid 2H (showing `Run 3` still exhibited BPM lock-in on `7/10` queries while `Stage 2` matched density, holds, and 2H coordination smoothly across BPM), and cached a 4-axis interactive DP12 search index (`runs/dp12_search_index_run9/`, `622` non-test `train+val` DP12 charts / `26,019` passages, splitting `dp_explicit` into `dp_hold` 16d + `dp_sync` 8d; `test` sealed).
  - **Keep experimental** on `exp/dp-event-fusion` until **Gate 3 (Tier 3 blind 2H SVG A/B on physical `ms` axis: Stage 2 Event DP `final factorized` vs. adopted `Run 3` grid 2H)** validates real human two-hand play-feel.

## 2026-12-26 — Stage 2 Variable-Length DP Chart Segmentation & Interactive Search (`exp/dp-segmentation`)

- **Goal:** Partition full-length IIDX DP charts into musically and mechanically coherent variable-length passages (`2–8` bars, active segments capped at `≤16.0 s` within Stage 1/2's training horizon) without retraining, and connect them to a 4-axis interactive DP12 search index and viewer (`test` strictly sealed).
- **Method (`iidx_dp/dp_segmentation.py`):**
  - Build bar-snapped atomic units (`4 beats`) with candidate boundaries at meaningful BPM changes (`|log(bpm_new/bpm_old)| ≥ 0.05`, discounted penalty at `≥ 0.20` soflan) and hold-free long rests (`≥ 1500 ms`).
  - Extract dense full-chart Stage 1 (`H3`) + Stage 2 (`DPFusionModel`, `coord_layer="final"`) sequences via 50%-overlapped `16.0 s` sliding windows (`stride = 8.0 s`), stitching only each window's contextualized center interval (eliminating OOD length extrapolation and $O(L^2)$ full-chart memory spikes).
  - Aggregate mirror-invariant per-unit 4-axis features (`hand_pattern` `0.35`, `dp_coord` `0.30`, `dp_explicit` `0.20`, physical `intensity` `0.15`) using train-fitted means (unbiased across variable unit lengths) and solve globally optimal partitioning via $O(M \cdot K_{\max})$ exact DP (`split_penalty=0.70`, `short_segment_penalty=0.35`, `max_segment_beats=32`, `max_segment_ms=16_000`).
  - Encode active variable-length segments directly inside the `≤16 s` horizon (with overlapped fallback for rare indivisible `>16 s` slow bars and explicit hold preservation for hold-only bars).
- **Verification & Empirical Stats (`test` sealed, Run 9 `seed42/best.pt`, corpus `22f5589b...`):**
  - **Offline tests:** `153/153` tests pass (`tests/test_dp_segmentation.py` verifies boundary rounding, soflan/rest/bridged-hold rules, single-window parity, multi-window stitching with holds spanning boundaries, exact `1P↔2P` mirror invariance, planted transition recovery, `>16 s` fallback, hold-only encoding, and `SearchIndex` `test`-sealing enforcement). Real `val` chart (`Almagest`) exact mirror invariance: `hand_pattern`/`dp_explicit` `max_abs_diff = 0.00e+00`, `dp_coord` `6.80e-08`.
  - **`val` preview (`47` DP10–12 charts, gitignored `runs/seg_preview_run9/segmentation_preview.html`):** `881` active (`18.74`/chart) + `10` rest segments; active length `p5=2.0`, `p50=4.0`, `p95=8.0` bars (`p50=5.82 s`, `max=16.0 s`, `100.0% ≤ 16 s`).
  - **Non-test DP12 segmented search index (`train+val` `622` charts, gitignored `runs/dp12_seg_search_index_run9/`):** `11,593` non-overlapping segments (`train 9,212` + `val 2,381`, `75.85 MB` vs. `26,019` / `176 MB` for fixed 4-bar overlap), `100.0% ≤ 16.0 s`, split reasons: `coord 5,702`, `density 1,940`, `sync 1,924`, `pattern 743`, `hold 414`, `rest 260`, `bpm 122`.
  - **Single-evaluator qualitative feel (unblinded, local viewer `iidx_dp/dp_search_server.py`):** User inspected segmented vs. prior encoder search results on `train+val` DP12 and judged Stage 2 segmented search clearly superior to earlier encoders; user chose to skip Gate 3 blind A/B for now and proceed directly to committing `exp/dp-segmentation`. *(Scoped strictly to single-evaluator unblinded impression; not a blind A/B proof.)*


### Run 10: Segmented Common Difficulty & Differentiable Critical-Skill Gauge Simulator (`exp/dp-difficulty`)

- **ID / Branch:** `exp/dp-difficulty` (built on `exp/dp-segmentation`, Run 9 `seed42/best.pt` frozen backbone)
- **Date:** `2026-12-26`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), IIDX DP12 non-test only (`train`: `494` charts / `491` full 4-gauge; untouched `val`: `128` charts / `128` full 4-gauge; `test`: `143` charts strictly sealed). Cached sub-units: `54,024` across `622` charts (`train` median `85` sub-units & `18` segments/chart, `27` `train` charts with `HCN > 0`).
- **Change & Hypothesis:** Partition each chart via Stage 2 `segment_chart()`, subdivide slow active units (`> 2.5 s`) into sub-units, extract strictly segment-local frozen Stage 1 (`H3 mid`) + Stage 2 (`DPFusion final`) features plus `40` explicit physical difficulty features (`CN` vs. `HCN` separated, union-of-keys hold occupancy, local soflan, muri scratch, home conflicts excluding `5+6`), score intrinsic scalar difficulty `d_t` per sub-unit, and aggregate via a differentiable critical-skill IIDX gauge simulator (`EC`/`NC` groove `22% → ≥80%`, `HC` survival with exact monotone `30%` low-life relief, `EXH` no-relief survival, batched bisection + 1-step IFT backward, `HC` anchored to exact identity, log-space physics parameters, and `S_REF = 8.0` decoupled affine calibration for `EC`/`EXH` + 4-knot monotone spline for `Zasa`).
- **Diagnostic Note (Run 1 → Run 2 simulator calibration fix, `train` fold 0 only):** Initial raw-space physics (`raw_c_gain_ec = 320`) + origin-centered `(a_g - 1)^2 + b_g^2` penalty froze large constants and compressed `EC` dispersion (`p_std = 1.54` vs. `y_std = 2.70`, fold-0 `EC MAE = 1.381`). Switching positive physics constants to log-space and decoupling slope/shift calibration around `S_REF = 8.0` immediately restored exact dispersion (`2.55/2.70`, `2.00/2.15`, `1.50/1.51`, `0.20/0.21`) and cut fold-0 `EC MAE` `1.381 → 0.960`, `EXH` `0.647 → 0.521`, `HC-EC` `1.030 → 0.697` before launching the full Run 2 CV sweep below.
- **Baselines & Ablations:** `B0` (14-feature tempo/density/HCN Ridge), `B1` (`x_exp` only + simulator), `B2` (frozen backbone + `x_exp` + non-simulator analytical pooling), `A1` (segment 1:1 collapsed + simulator), `M0` (side-aware sub-unit + simulator, no stamina), `M1` (`M0` + skill-independent stamina state `F_t`), `A2` (`FLIP+MIR+MIR` mirror-invariant sub-unit + simulator).
- **Seeds:** `42, 43, 44` × song-grouped 5-fold CV on `train` (`epochs=60`, `batch_size=64`, `patience=15`, `bisect_steps=16`, train-fold-only scalers).
- **Protocol note (FIX-07):** All historical Run 10 numbers above were produced with outer-validation early stopping (`cv_protocol="outer_early_stop"`, selection-biased because each outer fold's holdout selected its best epoch). Subsequent experiments default to unbiased `fixed` (exact epochs, outer holdout untouched) or `inner` (song-grouped inner holdout early stopping, then refit on the full outer training fold) CV protocols, with `train-OOF` diagnostics using only the fold model(s) that excluded each chart. Run 10 numbers are preserved verbatim here as historical results.
- **Results (strictly separated by evidence type):**
  - *Offline synthetic unit tests (`22/22` pass in `4.1 s`; `tests/test_{gauge_sim,difficulty_features,difficulty_model,train_difficulty}.py`):* `float64` IFT `gradcheck` (`max_err = 5.79e-8`), strict monotonicity across `30%` HC relief with zero spurious gain on `delta >= 0`, unbracketed 1-note chart finiteness, IIDX gauge physics invariants (late burst hurts `EC`/`NC` > `HC`, `HCN` hurts `HC`/`EXH` > `EC`, rest recovery helps `HC`, `EXH > HC > EC`), fractional-BPM `float64` timestamp alignment, union-of-keys `CN`/`HCN` separation, exact `1P↔2P` mirror symmetry (`< 1e-6`), strict segment locality (`< 1e-6`), zero `song_group_id` CV leakage, and `test`-split sealing. Independent Codex medium-effort code review passed after resolving all 2 P1 + 6 P2 findings.
  - *Song-grouped 5-fold CV on `train` DP12 (`n = 494`, 3-seed mean ± std; `val` untouched):*

| Variant | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE ($\rho$) | `HC−EC` MAE ($\rho$) | `EXH−HC` MAE ($\rho$) | Ereter Avg MAE (`3-seed ens`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Tempo/Density Ridge) | `1.490` (`0.718`) | `1.073` (`0.718`) | `0.864` (`0.631`) | `0.1128` (`0.719`) | `0.749` (`0.499`) | **`0.371`** (`0.747`) | `1.142` (`1.142`) |
| `B1` (Explicit-only + Sim) | `1.373 ± .013` (`0.775`) | `0.993 ± .005` (`0.780`) | `0.767 ± .006` (`0.738`) | `0.1056` (`0.775`) | `0.759` (`0.599`) | `0.419` (`0.687`) | `1.044` (`1.021`) |
| `B2` (Full + Analytical Pool) | `1.191 ± .061` (`0.837`) | `0.895 ± .039` (`0.827`) | `0.715 ± .039` (`0.765`) | `0.1182` (`0.744`) | **`0.701`** (`0.607`) | `0.421` (`0.731`) | `0.933` (`0.836`) |
| `A1` (Collapsed 1:1 + Sim) | `1.148 ± .030` (`0.842`) | `0.837 ± .024` (`0.851`) | `0.656 ± .009` (`0.810`) | `0.0907` (`0.827`) | `0.762` (`0.605`) | `0.393` (`0.742`) | `0.880` (`0.823`) |
| `M0` (Sub-unit + Sim) | `1.102 ± .022` (`0.854`) | `0.785 ± .007` (`0.863`) | `0.605 ± .001` (`0.838`) | `0.0872` (`0.846`) | `0.714` (`0.654`) | `0.390` (`0.746`) | `0.831` (`0.771`) |
| `M1` (`M0` + Stamina `F_t`) | **`1.086 ± .020`** (`0.856`) | `0.785 ± .008` (`0.866`) | `0.605 ± .003` (`0.842`) | `0.0873` (`0.848`) | `0.709` (`0.655`) | `0.389` (`0.740`) | `0.825` (`0.771`) |
| **`A2` (Mirror-Inv + Sim)** | `1.096 ± .017` (`0.854`) | **`0.768 ± .011`** (**`0.872`**) | **`0.585 ± .008`** (**`0.849`**) | **`0.0871`** (`0.848`) | `0.717` (`0.650`) | `0.394` (`0.738`) | **`0.816`** (**`0.768`**; `HC 0.719`, `EXH 0.552`) |

  - *Untouched `val` DP12 Lock-In (`n = 128`, 5-fold × 3-seed CV ensemble trained strictly on `train`; `0.0%` order violations across all variants):*

| Variant | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE ($\rho$) | `HC−EC` MAE ($\rho$) | `EXH−HC` MAE ($\rho$) | Ereter Avg MAE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Ridge) | `1.600` (`0.802`) | `1.151` (`0.781`) | `0.912` (`0.715`) | `0.1109` (`0.801`) | `0.725` (`0.610`) | `0.357` (`0.800`) | `1.221` |
| `B2` (Analytical Pool, ens) | `1.015` (`0.911`) | `0.720` (`0.918`) | `0.614` (`0.875`) | `0.0947` (`0.886`) | `0.606` (`0.753`) | **`0.312`** (`0.855`) | `0.783` |
| `M1` (Side-Aware + Stamina, ens) | `0.950` (`0.930`) | `0.668` (`0.928`) | `0.538` (`0.906`) | `0.0785` (`0.905`) | `0.547` (`0.773`) | `0.316` (`0.840`) | `0.718` |
| **`A2` (Mirror-Inv + Sim, ens)** | **`0.909`** (**`0.932`**) | **`0.645`** (`0.926`) | **`0.513`** (**`0.915`**) | **`0.0763`** (**`0.909`**) | **`0.533`** (**`0.777`**) | `0.322` (`0.823`) | **`0.689`** |
| *`A2` 3-seed per-seed `val` mean ± std* | `0.926 ± .027` | `0.656 ± .013` | `0.517 ± .011` | `0.0772 ± .0014` | — | — | — |

  - *Interactive qualitative diagnostic artifacts (gitignored, non-test `val` only):* `runs/dp12_val_lockin/difficulty_report_val_{a2,m1}.html` (`40` representative `val` charts each with synchronized sub-unit `d_t`, `d_eff`, `HCN`/`CN` load, `EC`/`NC`/`HC`/`EXH` trajectories, and click-to-inspect physical-`ms` SVG segment strips).
- **Key Takeaways & Decision:**
  - Every core architectural hypothesis won cleanly across 3 seeds in both CV and untouched `val`: frozen Stage 1/2 backbone (`-0.213` avg MAE vs. `B1`), differentiable gauge simulator (`-0.102` CV / `-0.094` `val` vs. `B2` with `3–6×` lower cross-seed variance and `-0.073` `val` `HC-EC` gap MAE), and sub-unit anti-dilution (`-0.049` CV vs. `A1`).
  - `A2` (`FLIP+MIR+MIR` mirror-invariant sub-unit scorer + differentiable gauge simulator) beat side-aware `M0`/`M1` on both CV (`0.816` vs. `0.825–0.831`) and untouched `val` (`0.689` vs. `0.718`), consistent with players freely applying `FLIP+MIR+MIR` on DP12 and smaller parameter variance on `494` charts.
  - **Keep experimental** on `exp/dp-difficulty`. Promising next controlled follow-ups: (1) combine `A2` + stamina (`use_stamina=True`), (2) add DP10–11 `Zasa`-only charts (`+1,235` train charts), (3) multi-seed Stage 2 backbone ensemble (`seed 42/43/44` Run 9 checkpoints), and (4) inspect `difficulty_report_val_a2.html` for human qualitative play-feel checks.

### Run 11: Residual Error Audit & 4-Step Controlled Improvement Ladder on `A2` (`exp/dp-difficulty`)

- **ID / Branch:** `exp/dp-difficulty` (controlled ablations on top of Run 10 `A2` at `30030bb`)
- **Date:** `2026-12-26`
- **Data / Fingerprint:** Same non-test DP12 split (`22f5589bd125...`, `train = 494`, `val = 128` untouched for all CV gates, `test = 143` strictly sealed).
- **Pre-Experiment Residual Audit of Run 10 `A2` (diagnostic, `train` OOF & `val` separated):**
  - *Abrupt BPM changes (soflan):* Largest systematic under-prediction source on both splits. Severe BPM ratio (`>=1.5x`) `train` OOF bias: `EC +0.89, HC +0.84, EXH +0.73`; no-rest BPM jump bias: `train` `EC +1.09, HC +0.87`, `val` `EC +0.91, HC +0.82, EXH +0.59` (`val` residual corr `HC +0.246, EXH +0.231`).
  - *Rapid scratch streams (`S→S`):* Absent from the 40-d explicit feature set (`val` `max_1s_scr` residual corr `EXH +0.265, HC +0.206`; largest `val` EXH under-predictions: `灼熱Beach Side Bunny +2.05`, `Level 5 +1.51`, `Peaktime Booster +1.17`).
  - *Ring-finger trills & far jump landings:* `2↔3 ≤ 160 ms` (`train` OOF corr `EC +0.142, HC +0.161`) and `S↔4..7 ≤ 250 ms` (`val` corr `EXH +0.182`).
- **Controlled Single-Variable Steps (song-grouped 5-fold CV on `train` `n = 494`, seeds `42, 43, 44`, `epochs=60`, `batch_size=64`, `patience=15`, `bisect_steps=16`; `val` untouched):**

| Step / Variant | Single Change vs. `A2` (`40-d`) | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE | `HC−EC` MAE | `EXH−HC` MAE | Ereter Avg MAE | Verdict |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`Run 10 A2`)** | `FLIP+MIR+MIR`, 40-d, no stamina | `1.0959 ± .0167` (`0.8540`) | `0.7679 ± .0115` (`0.8721`) | **`0.5854 ± .0081`** (**`0.8492`**) | `0.0871` | `0.7167` | `0.3936` | **`0.8164 ± .0058`** | **Keep** |
| **Step 1 (`S1`)** | `A2` + `use_stamina=True` | `1.0976 ± .0120` (`0.8510`) | `0.7775 ± .0164` (`0.8702`) | `0.5951 ± .0022` (`0.8463`) | `0.0880` | `0.7142` | `0.3957` | `0.8234 ± .0030` (`+0.0070`) | **Reject** |
| **Step 2 (`S2`)** | `A2` + sparse `log1p` + `exp_std_floor=0.25` | `1.1124 ± .0248` (`0.8491`) | `0.7923 ± .0066` (`0.8640`) | `0.6182 ± .0045` (`0.8343`) | `0.0876` | `0.7184` | `0.3900` | `0.8410 ± .0089` (`+0.0246`) | **Reject** |
| *Step 3 (`S3` raw, confounded)* | *`A2` + 14 mech feats via `float32`-quantized cache refresh* | *`1.1025 ± .0253` (`0.8513`)* | *`0.7787 ± .0120` (`0.8661`)* | *`0.6113 ± .0084` (`0.8355`)* | *`0.0864`* | *`0.7298`* | *`0.3789`* | *`0.8308 ± .0140` (`+0.0144`)* | *Invalid (`f32` bug)* |
| **Step 3 (`S3` clean)** | `A2` + 14 mech feats (`54-d`, exact `float64` `0.0` parity on `0..39`) | `1.0946 ± .0322` (`0.8526`) | `0.7674 ± .0143` (`0.8692`) | `0.6018 ± .0066` (`0.8381`) | `0.0866` | `0.7181` | `0.3896` | `0.8213 ± .0167` (`+0.0049`) | **Reject** |
| **Step 4 (`S4`)** | `A2` (`40-d`) + 2 non-negative simulator soflan params (`γ_slow`, `γ_jump`) | `1.0987 ± .0113` (`0.8549`) | `0.7659 ± .0160` (`0.8733`) | `0.5859 ± .0083` (`0.8477`) | `0.0881` | `0.7202` | `0.3974` | `0.8168 ± .0069` (`+0.0005`) | **Reject** |

- **Methodological Catch & Key Takeaways:**
  - *`float32` boundary quantization bug:* Refreshing `x_exp` from `float32`-saved `subunit_start_ms` shifted boundary notes across adjacent sub-units on `55.2%` of sub-units (`+0.0095` confounder on `S3`). Reconstructing exact `float64` sub-units via `build_atomic_units` + `build_subunits` verified `max_diff = 0.0` across all `622` charts on baseline cols `0..39`; any future cache rebuild should store `subunit_start_ms`/`end_ms` in `float64`.
  - *Small-sample MLP sensitivity (`n = 494`):* Adding 14 sparse explicit inputs (`40 → 54`) into `SegmentLocalDifficultyScorer` nearly tripled cross-seed variance (`±0.0058 → ±0.0167`) and systematically hurt peak-sensitive `EXH` (`+0.0165`) across all 3 seeds.
  - *Rare-event & low-signal limits of direct penalty/scaling tweaks:* `exp_std_floor=0.25` (`S2`) over-damped real sparse pattern spikes (`+0.0246`); `stamina` on `A2` (`S1`) added variance without improving `HC`/`EXH`; and adding 2 additive chart-level soflan scalars (`S4`) affected only `27–45/494` charts (`5–9%`) and yielded statistically flat CV (`+0.0005`, slight `HC ρ +0.0012`).
  - **Decision:** Reject `S1`–`S4`, keep `Run 10 A2` (`30030bb`, CV `0.8164`, untouched `val` `0.689`) as the active difficulty model on `exp/dp-difficulty`, and do not spend untouched `val` on non-improving candidates. Clean working tree confirmed at `30030bb`.

### Run 12: 30k-Step AMP Backbone Evaluation in Schema-v2 Search & Unbiased Difficulty Pipelines (`exp/dp-difficulty`)

- **ID / Branch:** `exp/dp-difficulty` (evaluating `exp/backbone-retrain` @ `2ba244a` 30k-step FP16 AMP Stage 1 `H3` + Stage 2 `DPFusion` checkpoints against Run 9 10k-step FP32 checkpoints with zero code changes)
- **Date:** `2026-12-26`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), non-test IIDX DP12 only (`train = 494`, `val = 128`, total `622` charts; `test = 143` strictly sealed).
- **Change & Hypothesis:** Swap only the frozen Stage 1 + Stage 2 event backbone from Run 9 (`10k` FP32, `runs/azure_run9_dp_fusion/seed42/named-outputs/run_dir/best.pt`) to the 30k-step FP16 AMP retrain (`runs/azure_run10_dp_fusion_30k/seed42/named-outputs/run_dir/best.pt`, `step=26000`, `1,556,788` params, weights saved in `float32`, fresh checkpoint-hashed `train`-only calibrators). Hypothesis: stronger 30k Stage 1/2 representations (`exp/backbone-retrain` 3-seed `val` 2H retrieval `factorized` MRR `0.5022 → 0.5261`, `dp_coord_only` `0.4583 → 0.4916`) transfer directly into both schema-v2 interactive DP12 search and downstream `A2` difficulty estimation.
- **Baseline:** Run 9 `10k` `seed42/best.pt` rebuilt under the exact same schema-v2 search index, schema-v2 `float64` difficulty feature cache, and unbiased `--cv-protocol inner` protocol (eliminating schema-v1 and `outer_early_stop` confounders).
- **Seeds:** Backbone `seed 42` for schema-v2 search indices and feature caches; difficulty CV seeds `42, 43, 44` × song-grouped 5-fold CV (`epochs=60`, `batch_size=64`, `patience=15`, `bisect_steps=16`, `--cv-protocol inner`).
- **Results (strictly separated by evidence type):**
  - *Schema-v2 DP12 `val` search proxy (`train+val` `622`-chart pool, `val` DP12 queries, `|Δlog BPM| <= 0.10`, `min_events >= 16`, exact unrounded `float32` `SearchIndex.score_query` parity `< 1e-6`, `runs/eval_search_10k_vs_30k_val_dp12.json`):*

| Cohort / Mode (`seed42`) | Subset (`n_10k / n_30k`) | MRR (`10k → 30k`) | Δ MRR | R@1 (`10k → 30k`) | R@5 (`10k → 30k`) |
| --- | --- | :---: | ---: | :---: | :---: |
| Fixed 4-bar / `split_4axis` (UI default) | `all` (`5,240 / 5,240`) | `0.4194 → 0.4425` | **`+0.0231`** | `0.3456 → 0.3693` | `0.4937 → 0.5229` |
| └ `hold` / `no_hold` / `high_async` | `915` / `4,325` / `2,306` | `0.4307→0.4497` / `0.4170→0.4410` / `0.3754→0.3983` | `+0.0190` / `+0.0240` / **`+0.0230`** | `+1.75` / `+2.50` / `+2.47%p` | `+2.84` / `+2.94` / `+2.82%p` |
| Fixed 4-bar / `combined_3axis` | `all` (`5,240 / 5,240`) | `0.4166 → 0.4374` | `+0.0207` | `0.3426 → 0.3647` | `0.4918 → 0.5137` |
| Fixed 4-bar / `dp_coord_only` | `all` (`5,240 / 5,240`) | `0.3784 → 0.4049` | **`+0.0265`** | `0.3111 → 0.3361` | `0.4443 → 0.4727` |
| Fixed 4-bar / `hand_pattern_only` | `all` (`5,240 / 5,240`) | `0.3747 → 0.3965` | `+0.0218` | `0.3025 → 0.3225` | `0.4481 → 0.4710` |
| Segmented / `split_4axis` (`11,684` vs `11,769` segs) | `all` (`2,076 / 2,084`) | `0.2797 → 0.3007` | **`+0.0210`** | `0.2144 → 0.2366` | `0.3348 → 0.3565` |
| Paired midpoint-anchored (`fixed` / `segmented`) | `2,037` / `2,042` | `0.3586→0.3767` / `0.2799→0.3003` | `+0.0181` / `+0.0204` | `+1.69` / `+2.20%p` | — |

  - *Cross-song ranking divergence diagnostics (fixed 4-bar `val` DP12, `5,258` queries, `exclude_same_song=True`, `|Δlog BPM| <= 0.10`):*
    - `split_4axis`: candidate score Pearson `r = 0.9833`, Top-1 exact agreement `41.7%` (overlap `44.8%` → **`55.2%` Top-1 changed**), Top-5 passage Jaccard `0.4121` (song Jaccard `0.4972`).
    - `dp_coord_only`: `r = 0.9247`, Top-1 exact `26.2%` (overlap `29.0%` → **`71.0%` changed**), mean Top-1 cosine `0.6460 → 0.6284` (less cone compression).
    - `hand_pattern_only`: `r = 0.9576`, Top-1 exact `31.7%` (overlap `34.4%`), hold-query Top-1 hold match `35.6% → 41.2%` without the explicit hold axis.
  - *Qualitative & blind-judging status (strictly separated from quantitative metrics):*
    - Built an interactive physical-`ms` HTML divergence gallery (`runs/diff_10k_vs_30k_val_dp12.html`, gitignored: top-20 `split_4axis` disagreements, top-15 `dp_coord` disagreements, top-8/+8 pairwise score shifts). Single evaluator inspected the examples and judged 30k chart understanding clearly stronger *(unblinded single-player impression; not a blind A/B proof)*.
    - Prepared a 40-item unique-song Gate 3 blind 2H A/B packet (`runs/tier3_dp12_val_30k_vs_10k_fixed/packet_blind.json`, balanced across `hold/no_hold × high/low_async`; awaiting blind scoring if formal confirmation is desired).
  - *Difficulty estimation — Unbiased `--cv-protocol inner` song-grouped 5-fold CV (`train` DP12 `n = 494`, schema-v2 caches, `A2`, 3 seeds `42/43/44`, `val` untouched during CV):*

| Backbone (`A2`, schema-v2, `inner` CV) | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE ($\rho$) | `HC−EC` / `EXH−HC` MAE | Ereter Avg MAE (`3-seed OOF ens`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `10k` (`Run 9 s42`, mean epoch `31.5`) | `1.1560 ± .0278` (`0.8492`) | `0.8205 ± .0052` (`0.8621`) | `0.6398 ± .0209` (`0.8316`) | `0.0930 ± .0011` (`0.8396`) | `0.7295` / `0.3919` | `0.8721 ± .0138` (`0.8081`) |
| **`30k` (`Run 10 s42`, mean epoch `34.7`)** | **`1.1458 ± .0348`** (`0.8500`) | **`0.8163 ± .0152`** (**`0.8692`**) | **`0.6218 ± .0126`** (**`0.8454`**) | **`0.0909 ± .0020`** (**`0.8461`**) | `0.7642` / **`0.3903`** | **`0.8613 ± .0200`** (**`0.8019`**) |
| *3-seed OOF ens (`10k → 30k`)* | `1.0775 → 1.0658` (`0.869→0.871`) | `0.7577 → 0.7589` (`0.881→0.889`) | `0.5892 → 0.5811` (`0.852→0.864`) | `0.0864 → 0.0862` (`0.862→0.867`) | `0.6796→0.7129` / `0.3717→0.3758` | `0.8081 →` **`0.8019`** |

  - *Difficulty estimation — Untouched `val` DP12 Lock-In (`n = 128`, saved 5-fold × 3-seed 15-model ensemble, `0.0%` order violations, `runs/dp12_val_lockin_v2_10k_vs_30k_a2_inner.json`):*

| Backbone (`A2`, schema-v2, `inner`) | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE ($\rho$) | `HC−EC` / `EXH−HC` MAE | Ereter Avg MAE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `10k` (3-seed per-seed mean ± std) | `1.0073 ± .0300` (`0.9190`) | `0.7319 ± .0113` (`0.9086`) | `0.5727 ± .0032` (`0.8958`) | `0.0781 ± .0009` (`0.9004`) | `0.5896` / `0.3438` | `0.7706 ± .0089` |
| **`30k` (3-seed per-seed mean ± std)** | **`0.9475 ± .0170`** (**`0.9338`**) | **`0.6977 ± .0272`** (**`0.9273`**) | **`0.5632 ± .0241`** (**`0.9001`**) | **`0.0756 ± .0008`** (**`0.9130`**) | **`0.5749`** / **`0.2995`** | **`0.7361 ± .0177`** |
| `10k` (15-model ensemble) | `0.9893` (`0.9222`) | `0.7199` (`0.9091`) | `0.5695` (`0.8980`) | `0.0769` (`0.9014`) | `0.5774` / `0.3422` | `0.7596` |
| **`30k` (15-model ensemble)** | **`0.9259`** (**`0.9384`**) | **`0.6847`** (**`0.9302`**) | **`0.5585`** (**`0.9009`**) | **`0.0746`** (**`0.9186`**) | **`0.5655`** / **`0.2952`** | **`0.7230`** (**`-0.0365`**) |

- **Key Takeaways & Decision:**
  - **Consistent transfer across both downstream tasks:** Under matched schema-v2 caches and unbiased `inner` CV, the 30k backbone beat 10k across every schema-v2 search slice (`+0.021–0.027` MRR), improved `train` CV across all 4 gauge MAEs and rank correlations (`EXH ρ +0.0138`, `HC ρ +0.0071`), and improved all 11 reported metrics on untouched `val` DP12 (`Ereter Avg -0.0365`, `EC -0.0634`, `HC -0.0352`, `EXH−HC -0.0470`, `HC ρ +0.0211`, `Zasa ρ +0.0172`).
  - **Remaining error modes:** Extreme rapid scratch streams (`Peaktime Booster` `val` EXH `9.42` vs. `11.56`) and abrupt soflan remain orthogonal ceilings to Stage 1/2 pretraining budget alone.
  - **Decision:** Adopt the `30k` Stage 1 + Stage 2 checkpoint family (`runs/azure_run10_dp_fusion_30k/seed{42,43,44}/named-outputs/run_dir/best.pt`) as the preferred experimental backbone for both schema-v2 search indices and DP12 difficulty caching on `exp/dp-difficulty`. Keep `exp/dp-difficulty` experimental until `main` consolidation.

### Run 12 OOF audit

- **2026-12-26, `exp/dp-difficulty`**. Post-hoc analysis of Run 12 DP12 train predictions only (fingerprint `22f5589bd125...`, 494 charts, 491 complete Ereter labels). No retraining or new validation evaluation.
- **Hypothesis.** The frozen 10k and 30k seed-42 pipelines make complementary errors. Align `runs/dp12_cv_v2_{10k,30k}_a2_inner/seed{42,43,44}/A2_train_oof_details.json` by chart ID and verify identical song-group folds. Average predictions per chart and gauge before computing MAE.

| A2 train OOF | Models per chart | EC | HC | EXH | Ereter mean | HC−EC | EXH−HC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10k | 3 | 1.0775 | 0.7577 | 0.5892 | 0.8081 | 0.6796 | 0.3717 |
| 30k | 3 | 1.0658 | 0.7589 | 0.5811 | 0.8019 | 0.7129 | 0.3758 |
| Equal 10k + 30k | 6 | 1.0356 | 0.7331 | 0.5712 | 0.7800 | 0.6728 | 0.3664 |

- Replacing only the 30k prediction for head seed 42, 43 or 44 with the corresponding 10k prediction gave three-model means of 0.7825, 0.7915 and 0.7992 respectively.
- Paired song-group bootstrap (5,000 draws, seed 42, chart-weighted percentile 95% intervals) gave 30k minus 10k **−0.0062 [−0.0430, +0.0304]** and six-model blend minus 30k **−0.0220 [−0.0405, −0.0029]**. These intervals condition on the saved predictions and omit retraining and selection uncertainty.
- **Decision.** Retain 30k A2. The six-model blend doubles prediction count and the replacements reuse the same OOF data. See [residual diagnostics and controlled follow-ups](DIFFICULTY_IMPROVEMENTS.md).

### Run 13: Controlled Post-Run-12 Difficulty Improvement Ladder (`E1`–`E6` + Combined `E2 + E6`, `exp/dp-difficulty`)

- **ID / Branch:** `exp/dp-difficulty` (sequential single-variable controls against frozen 30k `A2` per [DIFFICULTY_IMPROVEMENTS.md](DIFFICULTY_IMPROVEMENTS.md))
- **Date:** `2026-12-26`
- **Data / Fingerprint:** `v1_dp10_dp12_bms_ereter_20261223` (`22f5589bd125...`), IIDX DP12 `train` only (`494` charts, `491` complete Ereter labels); `val` kept untouched out of tuning; `test` strictly sealed.
- **Protocol:** Song-grouped 5-fold CV, schema-v2 caches, `--cv-protocol inner` (`inner_folds=4`, `epochs=60`, `batch_size=64`, `patience=15`, `bisect_steps=16`), 3 training seeds (`42, 43, 44`). Primary metric: arithmetic mean of `EC`, `HC`, `EXH` MAEs in original rating units (`ereter_mean_mae`), with `Zasa` reported separately and paired song-group bootstrap 95% CIs (`5,000` draws, seed `42`, chart-weighted percentile).
- **Results (`train` OOF only, strictly separated per experiment):**

| Exp | Change vs. Run 12 30k `A2` (`0.8019`) | Models | Per-Seed Mean ± Std | OOF Ens Ereter MAE | `EC` MAE ($\rho$) | `HC` MAE ($\rho$) | `EXH` MAE ($\rho$) | `Zasa` MAE ($\rho$) | `HC−EC` / `EXH−HC` | Paired Bootstrap 95% CI | Verdict |
| --- | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Run 12 `30k bb42` `A2` (`fold_seed=None`) | 3 | `0.8613 ± .0200` | `0.8019` | `1.0658` (`0.8710`) | `0.7589` (`0.8885`) | `0.5811` (`0.8639`) | `0.0862` (`0.8673`) | `0.7129` / `0.3758` | — | Baseline |
| **E1** | Predeclared new partition (`fold_seed=20261227`): `10k` / `30k` / 3× 1-for-1 / 6m blend | 3 / 6 | `10k .8666` / `30k .9059` | `10k .8045` / `30k .8397` / **6m `.7955`** | 6m `1.0512` (`0.8732`) | `0.7461` (`0.8834`) | `0.5894` (`0.8540`) | `0.0844` (`0.8688`) | `0.6970` / `0.3704` | `6m−30k: −0.0442 [−.0639, −.0245]` (`3×` 1-for-1: `.8285/.8196/.8027`) | **Replicated** |
| **E2 (3m)** | 3 distinct 30k backbones (`bb42/43/44`, avg over all 6 head-seed assignments) | 3 | `bb42 .8613`, `bb43 .8702`, `bb44 .8570` | **`0.7895 ± .0140`** *(vs 1-bb avg `.8106`)* | `1.0479` (`0.8811`) | `0.7462` (`0.8933`) | `0.5745` (`0.8676`) | `0.0847` (`0.8744`) | `0.6832` / `0.3695` | `4/6` beat `bb42`; all `6/6` beat all 4 $\rho$ & `HC−EC` | **Adopt** |
| **E2 (9m)** | Full `3 × 3` 30k backbone/head grid | 9 | — | **`0.7733`** | `1.0284` (`0.8872`) | `0.7286` (`0.8990`) | `0.5630` (`0.8730`) | `0.0834` (`0.8805`) | `0.6690` / `0.3648` | **`−0.0286 [−.0487, −.0077]`** (`p=.995`) | **Adopt** |
| **E3** | Add raw Ereter MAE loss (`lambda_raw_mae=0.25`; opt steps `233.3` vs `243.1`) | 3 | `0.8592 ± .0029` | `0.8045` | `1.0534` (`0.8708`) | `0.7608` (`0.8827`) | `0.5992` (`0.8540`) | `0.0850` (`0.8681`) | `0.7073` / `0.3735` | `+0.0025 [−.0173, +.0219]` (`p=.401`) | **Reject** |
| **E4** | Bounded local IRT slope $\alpha_t$ (`max ±0.5`, `lambda=0.05`; opt steps `265.5`) | 3 | `0.8647 ± .0468` | `0.8091` | `1.0884` (`0.8755`) | `0.7688` (`0.8890`) | `0.5702` (`0.8705`) | `0.0864` (`0.8695`) | `0.6923` / **`0.3479`** | `+0.0072 [−.0114, +.0249]` (`p=.222`) | **Reject** |
| **E5** | Max active sub-unit `2.5 s → 1.0 s` (`43,027 → 82,727` sub-units; `0` seg/event diff) | 3 | `0.8849 ± .0048` | `0.8374` | `1.1129` (`0.8694`) | `0.7939` (`0.8794`) | `0.6054` (`0.8566`) | `0.0894` (`0.8611`) | `0.7285` / `0.3872` | `+0.0355 [+.0043, +.0673]` (`p=.012`) | **Reject** |
| **E6** | Cross-fitted chart-level Ridge for `no_rest_bpm_jump > 0` (`n=26`, `0` outside cohort) | 3 | **`0.8365 ± .0192`** | **`0.7733`** | `1.0327` (`0.8778`) | `0.7270` (`0.8956`) | `0.5601` (`0.8699`) | `0.0851` (`0.8680`) | `0.7128` / `0.3723` | **`−0.0287 [−.0500, −.0091]`** (`p=.999`) | **Adopt** |
| **E2+E6 (3m)** | Combined winners at matched 3-model budget (avg over all 6 head-seed assignments) | 3 | — | **`0.7603 ± .0133`** *(range `.7405–.7770`)* | `1.0107` (`0.8881`) | `0.7159` (`0.8997`) | `0.5544` (`0.8737`) | `0.0836` (`0.8755`) | `0.6826` / `0.3660` | `6/6` beat Run 12 (`−0.0250` to `−0.0615`) | **Adopt** |
| **E2+E6 (9m)** | Combined winners full `3 × 3` grid | 9 | — | **`0.7430`** | **`0.9891` (`0.8942`)** | **`0.6978` (`0.9051`)** | **`0.5420` (`0.8784`)** | **`0.0824` (`0.8818`)** | **`0.6675` / `0.3612`** | **`−0.0590 [−.0876, −.0306]`** (`p=1.000`) | **Adopt** |

- **Diagnostics & Constraints Verified:**
  - *E1 partition sensitivity:* On `fold_seed=20261227`, single-backbone `30k` shifted `0.8019 → 0.8397` while `10k` stayed at `0.8045` (`30k − 10k = +0.0352 [−0.0015, +0.0715]`), confirming outer partition sensitivity is large; encoder-diversity blending replicated strongly across all three 1-for-1 replacements and the 6-model blend.
  - *E2 segmentation & provenance:* Each 30k seed (`42/43/44`) used its own checkpoint-keyed train calibrator and schema-v2 cache (`54,129` total sub-units identical; `train` segments `9,489 / 9,399 / 9,340`; pairwise internal boundary F1 `0.9269–0.9365`).
  - *E3 tradeoff confirmed:* Raw MAE reduced under-prediction bias (`EC +0.215→+0.141`, `HC +0.224→+0.155`, `EXH +0.194→+0.157`) and improved `EC` (`−0.0124`) and cross-seed std, but regressed `EXH` (`+0.0181`) and `HC`/`EXH` $\rho$.
  - *E4 identifiability tradeoff confirmed:* Local $\alpha_t$ cut `EXH−HC` gap MAE (`0.3758 → 0.3479`, std ratio `0.732 → 0.759`) and lifted all 4 $\rho$, but doubled cross-seed std (`±0.0200 → ±0.0468`; `s44` drifted to `0.9259`) and regressed `EC`/`HC` MAE.
  - *E5 invariants & failure:* Verified `0` segment mismatches, `0` event boundary errors, and `0.00e+00` judged-total diff; 1.0 s sub-units degraded every gauge and even top-10% scratch streams (`EXH 0.6679 → 0.7368`) and short bursts (`0.6035 → 0.6171`).
  - *E6 cohort isolation & additivity:* Strictly zero change outside the cohort (`max_abs_diff = 0.00e+00`, `0.0%` order violations); inside the 26-chart labeled cohort on `E2+E6 (9m)` vs `E2 (9m)`, MAE dropped `EC 1.7418 → 1.0005` (`bias +1.407 → −0.013`), `HC 1.5308 → 0.9491` (`+1.366 → −0.046`), `EXH 1.1000 → 0.7031` (`+1.031 → −0.067`), `Zasa 0.1020 → 0.0830`. Gains from `E2` and `E6` combined additively (`E2+E6(9m) − E2(9m) = −0.0304 [−0.0513, −0.0114]`, `E2+E6(9m) − E6(3h) = −0.0303 [−0.0511, −0.0091]`).
  - *Locked `val` DP12 verification (`n = 128`, saved 45 fold checkpoints + `train`-OOF-fitted `SoflanJumpCorrector`, `0.0%` order violations, `runs/dp12_val_lockin_v2_e2_e6/val_summary_e2_e6.json`; `test` strictly sealed):*
    - Run 12 `bb42` (15m): Ereter **`0.7230`** (`EC 0.9259`, `HC 0.6847`, `EXH 0.5585`, `Zasa 0.0746`, `HC−EC 0.5655`, `EXH−HC 0.2952`)
    - `E6` only `bb42` (15m): **`0.6780`** (`−0.0451 [−.0864, −.0129]`, `p=.999`)
    - `E2` only (15m 6-perm avg / 45m): **`0.7136 ± .0066`** / **`0.7092`** (`−0.0138 [−.0444, +.0158]`, `p=.820`)
    - **`E2 + E6` (15m 6-perm avg / 45m):** **`0.6731 ± .0062`** / **`0.6685`** (**`−0.0545 [−.0998, −.0137]`**, `p=.995`; `EC 0.8513 [ρ .9411]`, `HC 0.6286 [ρ .9352]`, `EXH 0.5256 [ρ .9136]`, `Zasa 0.0727 [ρ .9165]`, `HC−EC 0.5442`, `EXH−HC 0.2888`). Inside the 10-chart `val` jump cohort, MAE dropped `EC 1.231→0.707`, `HC 1.251→0.657`, `EXH 1.039→0.594` with `0.00e+00` change on the 118 non-jump charts.
- **Decision:** Reject `E3`, `E4`, and `E5` (removed rejected experimental hooks from core code). **Adopt `E2 + E6`** (multi-backbone 30k `seed 42/43/44` `A2` + leak-free cross-fitted no-rest BPM jump chart corrector in `iidx_dp/soflan_correction.py`, plus `--fold-seed` in `iidx_dp/train_difficulty.py`) on `exp/dp-difficulty`. Keep `test` strictly sealed.
