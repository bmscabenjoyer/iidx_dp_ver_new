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
| 2026-12-23 | Validate retrieval first using multi-axis factorized similarity (`local_cnn`, `context_tr`, `explicit`) across 3 separated tiers: synthetic probes, tempo-controlled `val` proxy probes (split by source), and blind A/B SVG judging. | Avoids zero-sum single-vector collapse, enforces tempo-controlled baselines, and keeps evidence types strictly separated while `test` remains sealed. |
| 2026-12-23 | Adopt the shared-stem canonical 1D CNN + 4-layer side-aware RoPE Transformer (`DPChartEncoder`, `2.34M` params) pretrained with Stage 1 mixed joint/single-hand Masked Span Reconstruction (`iidx_dp` baseline) onto `main`. | Verified across 3 seeds (`42, 43, 44`) on `val` (`iidx_dp` 2H `context_tr` `R@1 0.3777 ± 0.0039` / `MRR 0.5221 ± 0.0045` vs. `B1` `0.3316 / 0.4771` and `B0` `0.3123 / 0.4155`, exact mirror invariance `1.0000`). See [EXPERIMENTS.md](EXPERIMENTS.md) for anisotropy and OOD `bms_delta` follow-ups. |
| 2026-12-24 | Keep `--sources iidx_dp` (`DP10–12`) as the default Stage 1 pretraining source mix; reject unweighted `+BMS δ` mixing. | Matched 3-seed Run 2 ablation (`iidx_dp + bms_delta`, `23.7%` BMS) regressed every learned axis on Tier 1 synthetic hold/scratch/spread probes, tripled `iidx_dp` `val` cross-seed std (`±0.004 → ±0.015`), and gave zero retrieval gain on `bms_delta` `val` over Run 1's zero-shot transfer. Keep `bms_delta` in the corpus for OOD evaluation and future source-conditioned/reweighted tests only. |
| 2026-12-24 | Adopt `train`-fitted mean-centering (`AxisCenterCalibrator`, saved as `axis_calibrator.npz`) for learned retrieval axes (`local_cnn`, `context_tr`) alongside z-scored `explicit` descriptors. | 3-seed Run 3 ablation (`exp/axis-calibration`) showed simple mean-centering eliminates MAE cone anisotropy (`cos ~0.95 → ~0.06`), preserves tempo-carrying variance (which `abtt`/`whitening` damaged on Tier 1) and exact `1.0000` mirror invariance, and lifts `val` `combined` MRR from `0.3264 → 0.5207` (1H), `0.4757 → 0.6684` (2H `iidx_dp`), and `0.6887 → 0.8466` (2H `bms_delta`). |
| 2026-12-24 | Reject self-augmented Stage 2 instance-discrimination contrastive fine-tuning (`exp/stage2-contrastive`); keep `Stage 1 MAE + train-fitted mean-centering` as the active retrieval model on `main`. | 3-seed Run 4 (`2,000` steps, Choice B InfoNCE + 100%-frequency gated `1H-MIRROR` hinge) converged on contrastive loss but collapsed `2H context_tr` effective rank (`15.3 → 6.1`), regressed Tier 1 (`1H local_cnn` `0.8148 → 0.5926`), and halved Tier 2 `val` `combined` MRR (`iidx_dp` `0.6684 → 0.3459`, `bms_delta` `0.8466 → 0.5512`) below `explicit` alone. Archived on `exp/stage2-contrastive`; see [EXPERIMENTS.md](EXPERIMENTS.md). |

## Carried-Over User Play-Feel Notes (Reference, Single Player)

These preferences were stated by the user during `iidx_dp_production` work. They describe **one player's feel** and can be refined with new human judgments:

- **Tempo:** Around 150 BPM, `±10%` (`135–165`) feels similar; large tempo differences (e.g., `≥30%`) feel different.
- **Mirroring:** For *pattern similarity*, treat 2P as the mirror of 1P. (Clear *difficulty* still differs by handedness.)
- **Scratch:** Short key↔scratch transition pressure (`<150 ms`) matters for search; bare scratch ratio, long gaps, and interiors of long scratch streams matter little.
- **Axis vs. chord jack:** Repeating a chord while keeping one key anchored is an axis; repeating the identical chord is closer to a chord jack. Row spacing matters.
- **Holds & 5+6:** Mixing in holds changes how a pattern feels. Playing `5` with thumb alongside `6` (`5+6`) is not treated as an awkward home-map conflict.
- **Muri scratch:** Group `S + canonical keys 4–7` as one category for heuristics. (Note: dedicated muri difficulty calibration was paused in `iidx_dp_production` due to tiny sample count.)

## Open Questions

- Tier 3 blind A/B human play-feel validation (`mean-centered Stage 1 MAE combined` vs. `B0` explicit) to identify real retrieval errors before considering any future metric-learning stage (e.g., frozen-backbone or human-pair/multi-passage tuning).
- Downstream difficulty and segmentation heads on top of the adopted backbone (and whether source-conditioned/downweighted BMS helps difficulty later).
- Documentation language preference if Korean docs are preferred later.
- License and GitHub visibility / remote repository.
