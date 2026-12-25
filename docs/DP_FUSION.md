# Stage 2: Event-Based Two-Hand DP Fusion

Status: **Gate 0 / Gate 1 / Gate 2 passed** across 3 seeds (`42, 43, 44`) on `exp/dp-event-fusion` (Run 9). Remains experimental pending **Gate 3** (Tier 3 blind 2H SVG A/B); the adopted grid baseline on `main` and Stage 1 `H3` checkpoints remain unchanged.

## Current Status · 2026-12-26 (Run 9)

- **Modules & Tests (`146` offline tests pass, `40` Stage 2 tests):**
  - Core pipeline: `iidx_dp/dp_masking.py`, `iidx_dp/dp_sampling.py`, `iidx_dp/dp_model.py`, `iidx_dp/eval_dp.py`, `iidx_dp/pretrain_dp.py`, `jobs/azureml_pretrain_dp.yml`.
  - Readout & evaluation: `iidx_dp/dp_readout.py`, `iidx_dp/eval_dp_probes.py`, `iidx_dp/eval_dp_retrieval.py`.
  - Independent high-effort review passed after fixing opposite-hand hidden-hold timing leakage, visible-timestamp `require_async`, `hold_val.with_opp_hold` alignment, H3 corpus fingerprint verification, and checkpoint overwrite guards.
- **Gate 1 (3-seed `val` reconstruction vs. frozen `H3` alone on identical masks):**
  - Passed on every metric: `val key_ap 0.5350 → 0.5586 (+0.0236)`, `scratch_ap 0.6340 → 0.7095 (+0.0755)`, `exact 23.24% → 26.04% (+2.80%p)`, `hold_val with_hold +0.0405`, `with_opp_hold +0.0351`, `async_val key_ap +0.0304`, `timing MAE 50.33 → 48.22 ms (-2.11 ms; k1 -2.53 ms; irregular -2.94 ms)`.
  - Checkpoints: `runs/azure_run9_dp_fusion/seed{42,43,44}/named-outputs/run_dir/{best.pt,latest.pt,metrics.jsonl}` (`seed42 best.pt` CPU parity `val_objective 0.6454`).
- **Gate 2 (3-seed `DPProbes5` & full-`val` 375-chart 2H retrieval, `14,918` eligible queries):**
  - Exact single-pass `1P↔2P` mirror invariance (`mirror_min_cos = 1.000000`) on every axis.
  - Trained Stage 2 (`final`) `dp_coord_only` beat random-2H by `+0.0229` MRR (`0.4354 → 0.4583 ± .0015`).
  - `factorized` (`final`) reached **`0.5022 ± .0029`** all MRR (`0.5828` hold, `0.4879` no-hold, `0.5008` async) and **`15/15`** on `DPProbes5`, beating `hand_only` (`0.4591`), `hand_plus_explicit` (`0.4622`), and random-DP `factorized` (`0.4844`).
- **Local qualitative artifacts (gitignored, `test` sealed):**
  - `runs/nn_preview_run9_dp_2h/nn_gallery.html` — 10-category `val` physical-`ms` Top-5 NN gallery (`Stage 2` vs. `Run 3`).
  - `runs/dp12_search_index_run9/` — cached 4-axis (`hand_pattern`, `dp_coord`, `dp_hold` 16d, `dp_sync` 8d) index over all `622` non-test IIDX DP12 charts (`train+val`, `26,019` passages).
- **Next step (Gate 3):** Run Tier 3 blind 2H SVG A/B judging (`Stage 2 Event DP` vs. `Run 3` grid 2H, physical `ms` axis) before deciding on `main` adoption, joint fine-tuning, or downstream difficulty/segmentation heads. See [EXPERIMENTS.md](EXPERIMENTS.md) for full Run 9 tables.

## 1. Goal & Motivation

Stage 1 (`H3` + event-native 8-dim explicit hold axis) passed blind 1H SVG judging on `val` (`37–2`, `p = 2.84e-9`, single evaluator), but a single-hand encoder cannot observe two-hand DP coordination:

- **Cross-hand timing & phase (`Δt`):** simultaneous chords (`< 1 ms`), zure (`≤ 18 ms`), clean alternation, and staggered/polyrhythmic offsets (`~34.5%` of DP12 presses are async `> 18 ms`).
- **Two-hand geometry:** symmetric DB (`1P 1→7` + `2P 7→1`) vs. directional left-to-right sweeps (`1P 1→7` + `2P 1→7`), outer splits vs. center clusters, and hand-off balance.
- **Cross-hand hold occupancy:** holding a CN/HCN/BSS/MSS on one hand while the opposite hand plays active patterns.
- **Mirror symmetry vs. handedness:** `1P↔2P` swap must be strictly mirror-invariant for *pattern similarity*, while keeping `1P` (left) and `2P` (right) streams separable for future *difficulty* heads.

Stage 2 fuses both hands directly in continuous physical `ms` on top of a **frozen Stage 1 `H3`** encoder first (3-seed verified) before considering any joint fine-tuning.

## 2. Representation & Data Contracts (`iidx_dp/dp_masking.py`)

- **Dual-Stream Interleaved Events (no 10 ms grid round-trip):**
  - Extract `1P` (`L1` events) and `2P` (`L2` events) independently via `extract_hand(ev, side, start_ms, end_ms)` so one hand's density never truncates the other and silent hands with continuous holds are preserved.
  - Keep the exact `HandInputs` contract for each hand (`hand_1p`, `hand_2p`).
- **Opposite-Hand Instantaneous Hold Occupancy (`opp_hold_1p: (L1, 8)`, `opp_hold_2p: (L2, 8)`):**
  - For each visible timestamp `t` on hand `s`, compute an 8-lane binary float32 vector indicating which canonical lanes on the opposite hand `1 - s` are actively held at `t` (starting from `other.active_hold_at_start`, active through `[start, end]`).
  - **Strict zero-leakage rule:** Opposite-hand occupancy is computed strictly from `other_inputs` (never raw hidden timestamps). Whenever `time_hidden[i]` is `True` on hand `s`, OR a visible timestamp on hand `s` falls strictly inside a hidden timing span `(t_left, t_right)` of the opposite hand, `opp_hold[i]` MUST be zeroed (`0.0`) and `opp_hold_valid[i] = False`.

## 3. Architecture (`iidx_dp/dp_model.py`)

- **Frozen `H3` Backbone:**
  - Load a Run 8 `H3` `best.pt` checkpoint (`requires_grad=False`, forced `.eval()` inside `forward` so dropout never activates while frozen).
  - Run `H3` independently on `batch_1p` and `batch_2p` to obtain `(mid, context)` (`128-d` each).
  - *No frozen-logit shortcut:* Do not add frozen `H3` logits to Stage 2 output logits; the 2H Fusion Transformer's own hidden states must drive placement and timing heads directly so fused representations carry full integrated information.
- **Shared Per-Hand Input Projection (`d_model = 192`):**
  - Shared weights across `1P` and `2P`: project `cat([mid, context])` (`256 → 192`) + balanced-init `opp_hold` (`8 → 192`, zeroed where `~opp_hold_valid`) + `opp_hold_valid` (`1 → 192`) → `LayerNorm(192)`.
  - Concatenate streams into `x = cat([x_1p, x_2p], dim=1)` of shape `(B, L1 + L2, 192)`.
- **Dual-Stream Relational Continuous-Time Attention Bias (`3` Pre-LN layers, `6` heads, `ffn_mult=2`, `dropout=0.1`, ~`1.0M` trainable params):**
  - Every pair `(i, j)` receives a learned bias conditioned strictly on `(same_hand, Δt_ms, within_hand_order)` — **no absolute `1P/2P` side embedding inside the backbone**:
    - **Same-hand pairs (`side_i == side_j`):** within-hand order `[log1p(|Δidx|), Δidx > 0, Δidx < 0]` + visible time `[log1p(|Δt|/50), log1p(|Δt|/250), sign(Δt), pair_vis]`.
    - **Cross-hand pairs (`side_i != side_j`):** multi-scale visible time `[log1p(|Δt|/18), log1p(|Δt|/50), log1p(|Δt|/250), pair_vis & (|Δt| <= 18), pair_vis & (|Δt| < 1), sign(Δt), pair_vis]` + per-head cross-hand offset.
  - **Single-pass exact mirror invariance:** Swapping `1P ↔ 2P` permutes `[x_1p, x_2p] → [x_2p, x_1p]` while preserving `same_hand`, `Δt`, and within-hand order identically. Thus `h_1p` and `h_2p` swap equivariantly (`max_diff < 1e-5`), any symmetric 2H pooling is **exact `cos = 1.0000` mirror-invariant in one forward pass**, and separate `(h_1p, h_2p)` outputs retain full handedness for downstream difficulty models.
  - Expose intermediate (`mid_1p`, `mid_2p` after layer 1) and final (`h_1p`, `h_2p`) sequences alongside shared `tap_head` (`192 → 8`) and `gap_head` (`384 → 192 → 1`).

## 4. Pretraining Objective & Leakage Prevention (`iidx_dp/dp_sampling.py`, `iidx_dp/pretrain_dp.py`)

- **Data:** IIDX DP10–12 `train` only (`corpus.chart_indices("train")`, `allow_test=False`, `16.0 s` windows, `test` sealed, BMS/SP excluded).
- **Zero-leakage Cross-Hand MAE:**
  - Sample `target_side ∈ {0, 1}` uniformly and `task ∈ {"placement", "timing"}` (50/50).
  - Mask `target_side` **before** frozen `H3` using `mask_hand` (30% target ratio, same span distribution as Stage 1); keep the opposite hand unmasked (allowing silent opposite hands naturally so single-handed sections work at inference).
  - Reuse `placement_loss` (`BCE + 0.5 * lane_CE`) and `timing_loss` (`10.0 * span KL`) on `target_side` directly.
- **Training recipe (initial 3-seed hypothesis, seeds `42, 43, 44` paired with Run 8 `H3` seeds `42, 43, 44`):**
  - AdamW (`lr=3e-4`, `weight_decay=1e-2`), warmup `500` steps + cosine decay over `10,000` steps, batch size `32`, gradient clip `1.0`, `best.pt` + `latest.pt` + full RNG resume.

## 5. Verification & Adoption Gates (Evidence Strictly Separated)

1. **Gate 0 (Offline Unit Tests):**
   - Hidden-target invariance: mutating masked `target_side` taps or interior timestamps leaves every tensor in `DPInputs`, `H3` features, attention biases, and model outputs bit-identical.
   - Exact `1P↔2P` swap equivariance (`h_1p ↔ h_2p`) and single-pass mirror invariance.
   - Silent opposite hand (with and without continuous holds), empty crops, padding invariance, and exact checkpoint resume continuity.
2. **Gate 1 (Reconstruction Gain vs. Frozen `H3`, 3 seeds on `val`):**
   - Evaluate Stage 2 and frozen `H3` alone on the **exact same fixed `val` masks** (`val_crops=256`, `hold_val_crops=64`, `async_val_crops=64`).
   - Stage 2 must cleanly beat frozen `H3` alone across all 3 seeds on placement (`key_ap`, `exact`) and cross-hand timing (`KL`, `MAE ms`, `k=1 MAE ms`).
3. **Gate 2 (2H Synthetic Probes & Full-`val` 2H Retrieval):**
   - Controlled 2H probes: sync (`≤ 18 ms`) vs. alternation at identical 1H patterns, symmetric DB vs. directional sweep, opposite-hand hold vs. tap-only, bilateral density vs. one-hand hand-offs, exact mirror invariance.
   - Full-`val` (`375` IIDX DP10–12 charts) tempo-controlled song-aware 2H retrieval comparing: Stage 2 factorized (`hand_pattern` + `dp_coord` + `dp_explicit`), `H3`-only symmetric 2H baseline (proving 2H fusion adds signal), random-2H control, `dp_explicit` only, and adopted `Run 3` grid 2H.
4. **Gate 3 (Tier 3 Blind 2H SVG A/B, physical `ms` axis):**
   - Blind 2H A/B judging (`Stage 2 Event DP` vs. adopted `Run 3` grid 2H) before any `main` adoption or joint fine-tuning.
