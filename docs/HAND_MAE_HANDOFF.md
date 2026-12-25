# Single-hand MAE implementation handoff

## Resume here · 2026-12-26

On `exp/hand-event-mae` (rebased cleanly onto `main` with all unused `event_*`
files removed; prior snapshot tagged `archive/hand-mae-pre-rebase-fcc9550`),
revised `H2` (CNN) and `H3` (CNN + 2-layer visible-time Transformer) pretraining,
hold/k1 validation diagnostics, and frozen observation probes are implemented
and verified across 3 seeds. The [Stage 1 design](HAND_MAE.md) remains
experimental and the grid baseline on `main` is unchanged. See
[the experiment log](EXPERIMENTS.md) (Run 8) for full 3-seed numbers.

- 106 offline tests pass (`41` single-hand tests including balanced input norms,
  zero-leakage `span_dur`/`visible_times_ms`, H3 visible-only attention bias,
  silent-hand continuous hold preservation, positional `chart_indices` indexing,
  padding/empty-crop invariance, exact H1/H2/H3 dropout resume, factorized
  `hand_readout` `.npz` persistence, 6-probe pattern eval, and deterministic
  `eval_hand_retrieval` tie-aware evaluation).
- Key Run 8 fixes over Run 7: direct single-hand extraction (`5.3×` faster),
  compact 5-channel holds (`0/40` dead channels), balanced input projections
  (eliminating the `9.4×` scratch init spike), visible `span_dur` + `timing_weight=10`,
  warmup + cosine LR (`schedule_steps` pinned), `best.pt` + full RNG resume,
  and larger validation (`val_crops=256`, `hold_val_crops=64`).
- Run 8 checkpoints are under `runs/azure_run8_hand_mae/{h2,h3}/seed{42,43,44}/named-outputs/run_dir/`
  (`best.pt`, `latest.pt`, `metrics.jsonl`; all 6 verified on CPU within `7.6e-6 ms`).
  `H3` strongly outperformed `H2` on every reconstruction metric (`key_ap 0.5175`
  vs. `0.4070`, `exact 22.34%` vs. `12.94%`, `hold_val key_ap 0.3941` vs. `0.2692`,
  `timing MAE 53.47 ms` vs. `59.90 ms` / uniform `70.32 ms`, `k=1 MAE 31.12 ms`
  vs. `36.98 ms` / uniform `40.99 ms`).
- Factorized single-hand readout (`iidx_dp/hand_readout.py`, `HandOutput.mid` +
  8-dim explicit hold axis with `CN`/`HCN` merged for pattern similarity and
  `BSS`/`MSS` junctions preserved) evaluated via `python -m iidx_dp.eval_hand_retrieval`
  across all `375` `iidx_dp` `val` charts (`29,907` eligible queries = `3,285` hold +
  `26,622` no-hold): `H3` `mid / ms_rate_resid` (`w_hold=0.25`) reached `0.3242` all MRR
  (`0.3743` hold / `0.3181` no-hold) and `H3` `ctx / mean_std_delta` reached `0.3293` all MRR
  (`0.3742` hold / `0.3238` no-hold), beating matched random `H0_TR` (`0.2531` / `0.2715` all MRR),
  `hold_axis_only` (`0.2926` hold MRR), and tie-aware `binary_hold_only` (`0.0376` hold MRR),
  with minimal tap-only drift (`-0.0011` MRR).
- Tier 3 blind 1H SVG A/B judging (single evaluator, `40` unique `val` songs,
  fixed `80 px/s` physical-`ms` axis, `14` hold + `26` no-hold): `Run 8 H3`
  (`mid / ms_rate_resid + w_hold=0.25`) beat adopted `Run 3` grid 1H **`37–2`**
  (`1 neither`, `94.9%`, `p = 2.84e-9`; hold `13–0`, no-hold `24–2`). Candidate
  diagnostics showed `Run 3` grid 1H latched onto exact BPM (`32/40` within `±0.5 BPM`,
  event-count MAE `11.85` vs. `4.55`), whereas `H3 + hold axis` matched density,
  pattern shape, and holds (`14/14` vs. `3/14`).
- Next step: Stage 2 frozen-`H3` two-hand DP fusion on `exp/dp-event-fusion`
  (see `docs/DP_FUSION.md`).
- Use `python -m iidx_dp.pretrain_hand --help`, `python -m iidx_dp.eval_hand_probes --help`,
  and `python -m iidx_dp.eval_hand_retrieval --help`. Data check on IIDX DP train
  (fingerprint `22f5589bd125...`) has 1 TAP + HCN release conflict (chart 686,
  row 36, raw lane 14) and 0 tied timestamps; `HandSampler` rejects conflicts
  and tied spans with counted retries capped at 64 attempts. Keep the source
  corpus unchanged.

```bash
git status -sb
.venv/bin/python -c 'import numpy, pandas, pyarrow, torch'
.venv/bin/python -m unittest discover -s tests
```

## Agreed scope versus experiments

- Train one shared canonical hand encoder first. Keep the opposite hand out of
  Stage 1. Use IIDX DP10-12, existing family splits and raw physical times.
  SP was authored for two hands; its transfer to one hand is unproven.
- Preserve event count and order. Hide placement or timing on a crop.
  Never reconstruct holds. Keep taps sharing a row with a start or release.
  Keep local and contextual event sequences available before pooling.
- Test single-hand quality before frozen DP fusion and later joint tuning.
  Finger assignments, fatigue, posture and load transfer need a separate model.
- [H0-H3 settings](HAND_MAE.md) are starting hypotheses. Scratch visibility,
  chord-count hints, timing loss, task proportions, crop length and Transformer
  depth remain experimental. No new model has passed an adoption gate.

## Player observations to test

These are one player's judgments. Use controlled pairs and blind evaluation.
Do not impose universal difficulty weights or hard timing boundaries.

| Observation | Matched comparison |
| --- | --- |
| A shifted staircase felt closer than reordered identical chords. | Compare 13→24→35 with 35→46→57 and 13→35→24. Retain absolute lanes. |
| Equal ms spacing feels similar across BPM. Surrounding speed may change the feel. | Hold central gaps at 100 ms. Vary BPM alone, then surrounding gaps alone. |
| Trill length matters. Other patterns remain uncertain. | Compare 4/8/16 alternating inputs at one rate. Keep event count and duration available. |
| Fast scratch returns feel harder than fast entry. | Compare key→S→key gaps of 100/300 and 300/100 ms at fixed chords. |
| Scratch streams form a distinct pattern. Distant scratch chords feel related but farther keys add load. | Separate stream interior from entry/return. Compare S+4 through S+7 in canonical coordinates. |
| Small offsets often feel simultaneous. Alternation can matter more under high hand load. | In Stage 2 vary phase at matched per-hand gaps, separately for easy and demanding patterns. |
| Random streams depend on how burden shifts across fingers. | Match density and lane histogram, change order. Preserve timing without assigning fingers. |

## Implementation checkpoints

### 1. Tokenization and hiding

- Use `event_tokens.extract_event_window(..., max_events_2h=None)`. Select
  one stream and gather its timestamps via `times_ms_2h[hand.map_to_2h]`.
  Discard the map before encoding. A merged-row cap can truncate one hand
  when only the other hand changes. Never round-trip through the 10 ms grid.
- In `hand_masking.py` separate model inputs from targets and decoder-only
  metadata. Keep times in ms, masks boolean and features float32. Distinguish
  hidden, absent and padded values. Do not expose original `hand.timing`.
- The existing `event_masking.apply_hand_event_mask_np` removes linked holds.
  `CanonicalEventHandStem.forward` also replaces the entire note embedding.
  Both behaviors conflict with visible hold context. Replace only the hidden
  attribute in the new path. Read new kind from `hold_start_kind` and old
  kind from `active_hold_in` when release and restart share a lane.
- Check same-lane conflicts against the corpus contract before filtering.
  Never let a hidden tap determine input eligibility. Hold-only rows can
  contribute all-negative labels on available lanes. Skip lane CE there.
- For k hidden times predict k+1 positive gap shares including both boundary
  gaps. Merge touching spans; keep visible anchors. With 100 and 500 ms
  anchors and hidden 150, 250, 300 ms the target is [0.125, 0.25, 0.125, 0.5].
  For fewer than three events skip timing safely. Avoid unbounded resampling.

### 2. Synthetic acceptance tests

Use fixed masks and change the raw target before rebuilding features.

- Change a hidden chord, including its size or scratch. On a hold endpoint
  remove all taps while preserving that event. Inputs must remain identical.
- Move hidden timestamps within anchors without changing order. Compare all
  input tensors, validity flags and attention biases. Targets must change.
- Change only the opposite hand, including its density. The chosen hand's
  inputs and unmasked evaluation embeddings must remain unchanged.
- Cover mirrored coordinates, holds spanning crop edges, same-lane restart,
  BPM changes, empty/short crops, adjacent spans and zero eligible lanes.
  Check padding invariance in eval mode and finite loss and gradients.

### 3. Encoder, training and evidence

Implement `hand_model.py` and `hand_objectives.py`, then `pretrain_hand.py`
and `eval_hand.py`. Verify a CPU forward/backward step and checkpoint resume.
Use a fixed validation mask set. H1 has no trained timing head. Compare H1
and H2 on shared placement and frozen probes; compare H2 timing to uniform
interpolation, including irregular spans. Report exposure counts per task.

Before remote training record the actual corpus fingerprint, split, seeds,
baseline, steps and hypothesis in [EXPERIMENTS.md](EXPERIMENTS.md). Use
train-only calibration and val diagnostics. Keep test sealed. Separate
reconstruction, synthetic probes, same-chart retrieval and human judgments.
Run 3 combined 2H MRR was 0.7500 vs 0.7401 for centered random features;
that proxy alone cannot establish perceptual quality. Do not copy results
from prior runs into the new experiment.
