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
  - *Tier 1 synthetic probes (tempo-controlled):*
    - 1H `local_cnn`: `0.2222` (`B1`) → **`0.7778 ± 0.0907`** (margin `-0.0020 → +0.0746 ± 0.0281`); 1H `combined`: `0.8889` (`B0`/`B1`) → **`0.9630 ± 0.0524`** (2/3 seeds `9/9`).
    - 2H `local_cnn`: `1.0000` (`B1`, margin `+0.0107`) → **`1.0000 ± 0.0000`** (margin `+0.0481 ± 0.0276`); 2H `context_tr`: `0.6000` (`B1`) → **`0.8667 ± 0.0943`** (margin `-0.0065 → +0.0062 ± 0.0049`).
  - *Tier 2 real `val` proxy retrieval (`iidx_dp`, `7,686` tempo-controlled queries):*
    - 1H `local_cnn`: `R@1 0.3169 ± 0.0045`, `R@5 0.6470 ± 0.0050`, `MRR 0.4647 ± 0.0038` (vs. `B1` `0.2710 / 0.4057` and `B0` `0.1993 / 0.2946`).
    - 2H `local_cnn`: `R@1 0.3673 ± 0.0047`, `R@5 0.6970 ± 0.0055`, `MRR 0.5144 ± 0.0045` (vs. `B1` `0.2929 / 0.4285`).
    - 2H `context_tr`: **`R@1 0.3777 ± 0.0039`, `R@5 0.7013 ± 0.0074`, `MRR 0.5221 ± 0.0045`** (vs. `B1` `0.3316 / 0.4771` and `B0` `0.3123 / 0.4155`); `mirror_mean_cos = 1.0000`.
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
  - *Reconstruction loss:* `train` ended `0.0801–0.1070` (vs. Run 1 `0.0580–0.0629`); mixed `val_loss` best `0.0774–0.1063` (not directly comparable to Run 1 `iidx_dp`-only `val_loss` `0.1115–0.1238` due to different `val` source mix).
  - *Tier 1 synthetic probes (regressed on every learned axis):*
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
