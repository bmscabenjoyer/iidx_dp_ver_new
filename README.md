# iidx_dp_ver_new

A clean-slate repository for **beatmania IIDX Double Play (DP)** chart understanding: representation learning, segmentation, similarity search, and difficulty estimation.

This project shares the **goals** of [`iidx_dp_production`](../iidx_dp_production) (and the earlier research repo `iidx-dp-difficulty`) while prioritizing a **human-understandable code structure and commit history**. Model architectures and modeling approaches are intentionally left open—new structures are preferred whenever they serve the goals more cleanly or accurately.

## Status

Repository initialized with agent instructions and domain/goal documentation. No model architecture or Python package layout has been locked in yet.

## Documentation

| File | Purpose |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Working rules for agents (`CLAUDE.md` imports this file) |
| [docs/GOALS.md](docs/GOALS.md) | Core goals, open design space, and lessons carried over from prior work |
| [docs/DOMAIN.md](docs/DOMAIN.md) | IIDX DP controls, timing, note types, ratings, and dataset realities |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Confirmed decisions and open design questions |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Log of hypotheses, runs, seeds, and outcomes |

## Reference Data

Charts, ratings, corpora, and checkpoints are never stored in Git. Shared read-only datasets live in sibling directories:

- Primary corpus (`v14_dp11_dp12_bms`, 2,220 charts, fingerprint `b02385a79d1ea906...`): `../dp_encoder/corpora/v14_dp11_dp12_bms`
- Auxiliary corpus (`dbr_sp`, 1,059 SP charts): `../iidx_dp_production/data/dbr_sp`

See [docs/DOMAIN.md](docs/DOMAIN.md) for split rules, schema details, and known data limitations.

## Quick Verification

Once code and tests are added, prefer offline synthetic unit tests as the default sanity check and keep `test` splits strictly sealed.
