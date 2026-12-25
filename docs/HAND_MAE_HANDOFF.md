# Single-hand MAE implementation handoff

## Resume here · 2026-12-25

On `exp/hand-event-mae` (from `exp/event-hybrid-mae` at `cb82ffb1bfb7`),
H1/H2 pretraining and reconstruction evaluation are implemented.
The [Stage 1 design](HAND_MAE.md) remains experimental. The grid baseline
is unchanged. See [the experiment log](EXPERIMENTS.md) for the completed
three-seed comparison. All six 10k checkpoints were verified on CPU.

- 105 offline tests passed. Continuous and resumed CPU runs matched exactly.
- Use `python -m iidx_dp.pretrain_hand --help`. Each validation writes
  `latest.pt` and appends to `metrics.jsonl`. Resume with the same settings,
  `--resume <path>/latest.pt` and a larger total `--steps`, or add `--eval-only`.
- Checkpoints are under `runs/azure_run7_hand_mae/{h1,h2}/seed{42,43,44}/named-outputs/run_dir/`.
  See `comparison.csv` in the run root. Next compare frozen pattern probes
  against random features before blind evaluation.
- Data check on IIDX DP train (fingerprint `22f5589bd125...`) found one
  TAP + HCN release cell (chart index 686, row 36, raw lane 14). No tied
  timestamps were found. `mask_hand` explicitly rejects conflicting crops.
  The sampler counts rejections and caps retries at 64 attempts. Keep the source corpus unchanged.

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
