# Decisions

Record confirmed decisions here so future sessions do not re-litigate settled choices. Change a decision only with explicit evidence and user confirmation.

## Repository Decisions

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-12-23 | Start `iidx_dp_ver_new` as a clean-slate implementation sharing the goals of `iidx_dp_production`, without committing to the same modeling approach. | Maintain a human-understandable code structure and commit history while staying open to better model structures. |
| 2026-12-23 | Keep agent instructions in `AGENTS.md` (with `CLAUDE.md` importing `@AGENTS.md`) and write code, comments, and docs in English by default. | Single source of truth across agents; matches the repo prompt and workspace root guidelines. |
| 2026-12-23 | Keep `main` free of experimental options, legacy shims, and unmerged prototypes. Use `feat/*`, `exp/*`, and `chore/*` branches. | Prevent repository sprawl and keep commit history readable. |
| 2026-12-23 | Do not commit charts, ratings, corpora, weights, `runs/`, or cloud identifiers/credentials; treat sibling datasets as read-only. | Preserve data licensing/safety and clean repo size. |

## Carried-Over User Play-Feel Notes (Reference, Single Player)

These preferences were stated by the user during `iidx_dp_production` work. They describe **one player's feel** and can be refined with new human judgments:

- **Tempo:** Around 150 BPM, `±10%` (`135–165`) feels similar; large tempo differences (e.g., `≥30%`) feel different.
- **Mirroring:** For *pattern similarity*, treat 2P as the mirror of 1P. (Clear *difficulty* still differs by handedness.)
- **Scratch:** Short key↔scratch transition pressure (`<150 ms`) matters for search; bare scratch ratio, long gaps, and interiors of long scratch streams matter little.
- **Axis vs. chord jack:** Repeating a chord while keeping one key anchored is an axis; repeating the identical chord is closer to a chord jack. Row spacing matters.
- **Holds & 5+6:** Mixing in holds changes how a pattern feels. Playing `5` with thumb alongside `6` (`5+6`) is not treated as an awkward home-map conflict.
- **Muri scratch:** Group `S + canonical keys 4–7` as one category for heuristics. (Note: dedicated muri difficulty calibration was paused in `iidx_dp_production` due to tiny sample count.)

## Open Questions

- Package layout (e.g., `iidx_dp/` vs. `src/iidx_dp/`) and dependency/lockfile tooling (`pyproject.toml` + `pip` vs. `uv`).
- Preferred test runner (`unittest` vs. `pytest`) and linter/formatter (`ruff`).
- First modeling architecture and which goal to build end-to-end first (data contract + baseline vs. representation learning vs. difficulty).
- Documentation language preference if Korean docs are preferred later.
- License and GitHub visibility / remote repository.
