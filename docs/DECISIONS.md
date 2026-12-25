# Decisions

Record confirmed decisions here so future sessions do not re-litigate settled choices. Change a decision only with explicit evidence and user confirmation.

## Repository Decisions

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-12-23 | Start `iidx_dp_ver_new` as a clean-slate implementation sharing the goals of `iidx_dp_production`, without committing to the same modeling approach. | Maintain a human-understandable code structure and commit history while staying open to better model structures. |
| 2026-12-23 | Keep agent instructions in `AGENTS.md` (with `CLAUDE.md` importing `@AGENTS.md`) and write code, comments, and docs in English by default. | Single source of truth across agents; matches the repo prompt and workspace root guidelines. |
| 2026-12-23 | Keep `main` free of experimental options, legacy shims, and unmerged prototypes. Use `feat/*`, `exp/*`, and `chore/*` branches. | Prevent repository sprawl and keep commit history readable. |
| 2026-12-23 | Do not commit charts, ratings, corpora, weights, `runs/`, or cloud identifiers/credentials; treat sibling datasets as read-only. | Preserve data licensing/safety and clean repo size. |
| 2026-12-23 | Use flat `iidx_dp/` package layout, `unittest`, and a minimal `pyproject.toml`. | Keeps paths shallow, matches sibling repos, avoids unnecessary test/install scaffolding. |
| 2026-12-23 | Adopt `schema_version = 1` corpus contract ([docs/DATA_CONTRACT.md](DATA_CONTRACT.md)) with `Corpus.open(..., allow_test=False)` sealing `test` by default. | Preserves full two-hand timing, hold state/kind, BPM-in-rest changes, full-precision Ereter `sort-value`, `MAXCL`, analytics counts, and DPBMS ratings while enforcing `test` sealing structurally. |
| 2026-12-23 | Include `DP10 + DP11 + DP12 + strict BMS δ` (3,196 charts) in the default corpus build while preserving `v14` song-to-split assignments; keep `DBR SP` separate/excluded. | Adds 976 IIDX DP10 charts offline without breaking DP11+DP12 split comparability or introducing DBR SP scratch/overlap skew. |
| 2026-12-23 | Adopt a `10 ms` (100 Hz) physical-time canonical-hand grid (`8×` stride → `80 ms` tokens), `16.0 s` pretraining crops, and `4-bar` (`16-beat`) bar-aligned retrieval passages. | Yields `0.000%` same-lane collisions on `train`, preserves `<18 ms` `zure`, holds, and BPM-in-rest continuity, and aligns `80 ms` tokens with fast DP12 16th-note streams. |
| 2026-12-23 | Validate retrieval first using multi-axis factorized similarity (`local_cnn`, `context_tr`, `explicit`) across 3 separated tiers: synthetic sanity probes (Tier 1), tempo-controlled song-aware `val` proxy probes split by source (Tier 2), and blind A/B SVG judging (Tier 3). | Avoids zero-sum single-vector collapse, enforces tempo-controlled baselines (`tempo_density`, `B0`, `B1+center`), keeps evidence types strictly separated while `test` remains sealed, and treats Tier 1 (9+5 single triplets) and `mirror_mean_cos = 1.0000` (guaranteed by construction) as sanity/invariance checks rather than model-selection proof. |
| 2026-12-23 | Adopt the shared-stem canonical 1D CNN + 4-layer side-aware RoPE Transformer (`DPChartEncoder`, `2.34M` params) pretrained with Stage 1 mixed joint/single-hand Masked Span Reconstruction (`iidx_dp` baseline) onto `main`. | Verified across 3 seeds (`42, 43, 44`) on `val` (`iidx_dp` 2H `context_tr` `R@1 0.3777 ± 0.0039` / `MRR 0.5221 ± 0.0045` vs. `B1` `0.3316 / 0.4771` and `B0` `0.3123 / 0.4155`, exact mirror invariance `1.0000`). See [EXPERIMENTS.md](EXPERIMENTS.md) for anisotropy and OOD `bms_delta` follow-ups. |
| 2026-12-24 | Keep `--sources iidx_dp` (`DP10–12`) as the default Stage 1 pretraining source mix; reject unweighted `+BMS δ` mixing. | Matched 3-seed Run 2 ablation (`iidx_dp + bms_delta`, `23.7%` BMS) regressed every learned axis on Tier 1 synthetic hold/scratch/spread probes, tripled `iidx_dp` `val` cross-seed std (`±0.004 → ±0.015`), and gave zero retrieval gain on `bms_delta` `val` over Run 1's zero-shot transfer. Keep `bms_delta` in the corpus for OOD evaluation and future source-conditioned/reweighted tests only. |
| 2026-12-24 | Adopt full-`train`-fitted mean-centering (`AxisCenterCalibrator`, saved as `axis_calibrator.npz`) for learned retrieval axes (`local_cnn`, `context_tr`) alongside full-`train` z-scored `explicit` descriptors, and evaluate Tier 2 with song-aware negatives (`~same_song`), a 2-feature `tempo_density` baseline, and a matched `B1+center` control. | Phase 1 audit fixed biased `prefix-200` (☆10-only) calibration and same-song sibling negatives (`70.8%` of `iidx_dp` `val` queries). Under the corrected protocol (`35,628` `train` passages), `Run 3` single learned axes beat `B1+center`, `tempo_density`, and `B0` on `iidx_dp` (`2H context_tr` `0.6348` vs. `B1+center` `0.5888`, `tempo_density` `0.4841`, `B0` `0.4474`), while `B1+center` `combined` (`0.7401` `iidx_dp`, `0.9103` `bms_delta`) nearly matches/beats `Run 3 combined` (`0.7500` / `0.9029`)—confirming Tier 2 `combined` MRR is a fingerprinting-prone regression floor and gating retrieval adoption on Tier 3 blind human A/B judging. |
| 2026-12-24 | Reject self-augmented Stage 2 instance-discrimination contrastive fine-tuning (`exp/stage2-contrastive`); keep `Stage 1 MAE + train-fitted mean-centering` as the active retrieval model on `main`. | 3-seed Run 4 (`2,000` steps, Choice B InfoNCE + 100%-frequency gated `1H-MIRROR` hinge) converged on contrastive loss but collapsed `2H context_tr` effective rank (`15.3 → 6.1`), regressed Tier 1 (`1H local_cnn` `0.8148 → 0.5926`), and halved Tier 2 `val` `combined` MRR (`iidx_dp` `0.6684 → 0.3459`, `bms_delta` `0.8466 → 0.5512`) below `explicit` alone. Archived on `exp/stage2-contrastive`; see [EXPERIMENTS.md](EXPERIMENTS.md). |

## Single-hand research direction (2026-12-25)

Start with IIDX DP hands independently before DP fusion. Keep event order
and count visible, reconstruct tap placement or physical timing, and retain
hold context without hold targets. Defer motor-load modeling. The grid model
remains adopted. See the [experiment design](HAND_MAE.md) and
[implementation handoff](HAND_MAE_HANDOFF.md).

- **2026-12-26 — Merge `CN` and `HCN` for pattern similarity; combine an explicit hold axis:**
  - `CN` and `HCN` share identical physical hand motion and differ only in gauge survival (difficulty, especially `HARD`/`EXH`). Merge them into physical key-hold geometry in the explicit hold axis and pattern probes (mirroring our `1P↔2P` similarity vs. difficulty split), while keeping full `CN`/`HCN`/`BSS`/`MSS` intact in raw `ChartEvents` for downstream difficulty heads. (Note: frozen Run 8 `H3` checkpoints still take 5-channel hold inputs; future encoder retrains may collapse key holds to 3 channels `[in_active, start, end]` if strict encoder-level `CN`/`HCN` invariance is needed.)
  - Do **not** add masked hold reconstruction targets without audio (musical hold length and tap-vs-hold choice are ill-posed from chart taps alone). Instead, keep holds as visible context in `H3` and combine a separate event-native 8-dim explicit hold axis (`iidx_dp/hand_readout.py`, `CN`/`HCN` merged, `BSS`/`MSS` junctions preserved) at retrieval readout.

## Carried-Over User Play-Feel Notes (Reference, Single Player)

These preferences were stated by the user during `iidx_dp_production` work. They describe **one player's feel** and can be refined with new human judgments:

- **Tempo:** Around 150 BPM, `±10%` (`135–165`) feels similar; large tempo differences (e.g., `≥30%`) feel different.
- **Mirroring:** For *pattern similarity*, treat 2P as the mirror of 1P. (Clear *difficulty* still differs by handedness.)
- **Scratch:** Short key↔scratch transition pressure (`<150 ms`) matters for search; bare scratch ratio, long gaps, and interiors of long scratch streams matter little.
- **Axis vs. chord jack:** Repeating a chord while keeping one key anchored is an axis; repeating the identical chord is closer to a chord jack. Row spacing matters.
- **Holds & 5+6:** Mixing in holds changes how a pattern feels. Playing `5` with thumb alongside `6` (`5+6`) is not treated as an awkward home-map conflict.
- **Muri scratch:** Group `S + canonical keys 4–7` as one category for heuristics. (Note: dedicated muri difficulty calibration was paused in `iidx_dp_production` due to tiny sample count.)

## Open Questions

- Tier 3 blind A/B human play-feel validation (`mean-centered Stage 1 MAE combined` vs. `B0` explicit and vs. `B1 untrained + center`) to measure real perceptual retrieval quality beyond same-chart fingerprinting before considering any future metric-learning stage.
- Downstream difficulty and segmentation heads on top of the adopted backbone (and whether source-conditioned/downweighted BMS helps difficulty later).
- Documentation language preference if Korean docs are preferred later.
- License and GitHub visibility / remote repository.
