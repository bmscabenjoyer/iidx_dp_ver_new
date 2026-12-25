# Stage 1: masked single-hand events

Status: experiment plan. The adopted grid baseline is unchanged.

See the [implementation handoff](HAND_MAE_HANDOFF.md) for current status, player observations and acceptance tests.

## Scope and data

Learn per-event vectors for local search, later segmentation and difficulty work.
Use IIDX DP10-12 only, with the existing song-family train/val split. Sample a
chart, a hand uniformly, and a 16 s window. Reject windows without a usable
target. Use raw ChartEvents, never a grid round trip. Avoid truncating a hand
according to the other hand's density. Keep test sealed. Keep SP and BMS out.

Use the same encoder on each hand. Canonical lane 0 is scratch, keys 1-7 run
away from it. Preserve side, exact ms, beat and BPM in source data. The encoder
sees only this hand's order, physical timing, tap lanes and hold context.
Keep the two streams aligned for future DP fusion. Do not infer fingering.

## Input and objectives

Keep events for taps, scratch, starts and releases. Keep the count and order
visible. Give each crop one task. Sample spans independently of tap content:
target 30% of rows, propose one row 60% of the time, otherwise 2-5.
Never split a chord. Preserve CN/HCN/BSS/MSS state on every masked row,
including inherited holds and simultaneous release/restart with distinct kinds.

- Placement hides all eight tap bits together. Embed scratch separately.
  Ignore occupied lanes in both BCE and conditional lane softmax; reject any
  conflicting tap label explicitly. Hold-only rows contribute negative BCE.
  Use BCE + 0.5 times lane cross entropy with uniform mass on true taps.
- Timing hides interior timestamps between two visible anchors. Rebuild
  log1p(gap_ms / 100) and validity for both adjacent gaps after hiding.
  No beat phase, original deltas, opposite-hand maps or time bias may expose
  hidden times. Score adjacent vector pairs, softmax over all gaps in each
  bounded span and minimize KL(target || prediction). Compare reconstructed
  ms error with uniform interpolation. This conditions on total duration.

## Experiments and gates

H0 is the random encoder. H1 uses placement alone. H2 changes task sampling
to equal probability placement or timing. Compare equal optimizer steps and
separately control for the lower placement exposure. Start with 128 channels,
three residual temporal convolutions (3/5/5), stride 1 and per-event normalization.
Retain unpooled outputs. H3 may add two 4-head Transformer blocks with order
bias and visible-only time bias. Later isolate chord-count hints and scratch
conditioning. Initial candidates: batch 32, AdamW 3e-4, 10k steps, seeds 42-44.
Use remote compute for training. No adoption from a single seed.

Report key/scratch AP, exact chord match, hold-conditioned performance,
timing KL and ms MAE separately. Test masked-target invariance and padding.
Probe order vs translation, speed vs surrounding tempo, trill length, hold
position, fast scratch returns and distant scratch chords. These reflect
one player's hypotheses. Same-chart MRR cannot establish play-feel quality.
Compare blind judgments against explicit and untrained controls.

After single-hand validation, try frozen DP fusion before joint fine-tuning.
Retain hold occupancy even when only the opposite hand acts. Evaluate near
synchrony and alternation at matched hand load. Motor load remains separate.
