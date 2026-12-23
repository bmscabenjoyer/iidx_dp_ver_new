# Project Goals & Prior Lessons

This document captures **what we are trying to build**—not a mandated model design. Prior implementations in `../iidx_dp_production` and `../iidx-dp-difficulty` are useful evidence, but any model structure may be replaced.

## 1. Core Goals

1. **Chart representation**
   - Learn or construct representations of DP charts that capture local motor/pattern structure, timing/speed, hold constraints, and two-hand coordination without relying on notation shortcuts (like raw grid indices alone).
2. **Chart segmentation**
   - Split charts into musically and mechanically coherent passages for browsing, search indexing, human judging, and difficulty modeling.
3. **Similarity search (one-hand, two-hand, full-song)**
   - Retrieve passages and songs that *feel* similar to play across configurable axes (pattern shape, tempo/rhythm, sequence/order, holds, coordination, fingering demands).
   - Provide mirror-invariant matching for pattern similarity while keeping side identity available where needed.
4. **Difficulty estimation**
   - Estimate clear/survival difficulty across gauge types (`EC`, `HC`, `EXH`, and normal gauge where labeled), accounting for local peak sections, recovery, hold demands, and handedness asymmetry.
5. **Human-in-the-loop evaluation & visualization**
   - Keep visual chart rendering and blind A/B judging lightweight and reproducible so modeling choices are checked against real player perception, not only proxy metrics.
6. **Maintainability**
   - Keep code, data contracts, docs, and Git history small and clear enough that a human can trace *what* exists and *why* it is there.

## 2. Open Modeling Space

Unlike `iidx_dp_production`, nothing commits this repo to:
- a specific encoder backbone (e.g., `v14l` MAE, RoPE factorized `cs2b`/`cs2c`, or Stage-2 `cs3`),
- a press-only input representation (holds and cross-hand signals may be first-class inputs from the start),
- a fixed downstream fingering simulator (`handsim`), or
- a specific calibration or gauge-warp model.

Good questions to consider before writing the first model:
- Should one unified model read both hands + holds + continuous time, or should pattern shape, timing, and cross-hand coordination stay modular?
- How should self-supervised objectives handle scratches, chords, holds, and long rests directly?
- How can source-domain differences (IIDX DP11/DP12 vs. BMS `δ`) be modeled cleanly without skewing DP behavior?
- What is the simplest strong baseline for each goal before adding complexity?

## 3. Key Lessons Carried Over from `iidx_dp_production`

These findings are empirical lessons from earlier work—verify them again if the data or modeling setup changes.

| Area | Lesson | Implication |
| --- | --- | --- |
| **Two-hand independence** | Treating 1P and 2P independently makes representations blind to cross-hand phase (`Δt`: simultaneous vs. alternating vs. staggered/polyrhythmic) and physical screen spread. DP12 `train`/`val` has ~34.5% asynchronous presses (`>18 ms`). | Preserve shared timestamps and two-hand geometry from the start. |
| **Handedness asymmetry** | Mirroring 2P into canonical hand coordinates is helpful for *pattern similarity*, but clear *difficulty* depends on handedness (e.g., left-hand vs. right-hand stamina/jacks/outer chords). | Support canonical coordinates for similarity and side-aware representations for difficulty. |
| **Scratch & chord blind spots** | Ignoring scratches in relative-movement targets silenced learning around landings (`key → scratch → key`); collapsing chords to a 1D center collapsed `4`, `3+5`, `1+7`, and denim. | Design inputs/targets that explicitly represent scratch transitions, chord shape/width, and multi-row holds/axes. |
| **Zero-sum single vectors** | Forcing shape, speed, order, holds, and coordination into one cosine vector caused trade-offs whenever a new signal was added. Early human judging (`n=47` resolved two-hand items) also showed speed-invariant shape alone matched player feel poorly. | Evaluate multi-axis / factorized representations and let tempo/rhythm carry appropriate weight. |
| **BMS skew** | Giving equal crops per chart let BMS `δ` (higher chord density, less than half the scratch rate, zero Ereter labels) dominate ~1/3 of pretraining signal. | Weight/condition by source domain or evaluate IIDX-only vs. mixed deliberately. |
| **Long-segment peak dilution** | Averaging long segments diluted short lethal bursts (e.g., HARD/EXH choke points, HCN drains) when paired with constant-error gauge curves. | Model short local windows and clustering when predicting survival difficulty. |
| **Holds are common and distinct** | ~46% of DP12 `train`/`val` charts contain holds (CN/HCN/BSS/MSS); players perceive held patterns differently from tap-only equivalents. | Do not drop hold state, releases, or hold types unless deliberately testing a tap-only baseline. |
| **Calibration regularization** | Strong L2 shrinkage toward a shape-only prior overwhelmed a small `tune` set (`n=22`) in Bradley–Terry calibration. | Use weakly informative / cross-validated priors and gather sufficient judge samples before locking weights. |
| **Evaluation hygiene** | Comparing against BPM-blind rule baselines mainly rediscovers that tempo matters. Single-seed wins and ungrouped splits produced false positives. | Always use tempo-controlled baselines, song-grouped splits, ≥3 seeds, and a sealed `test` split. |
| **Repository sprawl** | Long catch-all branches and accumulated experiment flags made earlier repos hard to read. | Keep `main` minimal, put experiments on `exp/*`, and delete dead paths promptly. |

## 4. Prior Benchmarks (Reference Only)

For orientation—not as targets to blindly reproduce—earlier `train`/`val` (and song-grouped CV) milestones in `iidx_dp_production` included:
- Historical DP12 HC difficulty CV MAE benchmark: `~0.521` (legacy 3-encoder ensemble) vs. `0.570` (`gauge_warp` single-model variant); exact protocol must be re-established cleanly here before comparing numbers.
- Remember: **different splits, labels, or corpora are not directly comparable.** Always note provenance and never peek at `test`.
