# Agent Instructions

This repository (`iidx_dp_ver_new`) is a clean-slate implementation targeting the same goals as `../iidx_dp_production` (beatmania IIDX Double Play chart understanding, search, segmentation, and difficulty estimation), while keeping a **human-understandable code structure and commit history**.

It is **not** required to reuse `iidx_dp_production`'s modeling approach (`v14l`, `cs2b`/`cs2c`, `cs3`, `handsim`, etc.). Treat prior repositories (`../iidx_dp_production`, `../iidx-dp-difficulty`) as reference context for domain facts, data contracts, and lessons learned—not as templates to copy verbatim.

This file takes precedence over `../AGENTS.md` inside this repository.

## Documentation Map

Read the relevant doc before designing, coding, or proposing an experiment:

| Need | File |
| --- | --- |
| Project goals, open modeling space, and prior lessons | [docs/GOALS.md](docs/GOALS.md) |
| IIDX DP rules, coordinates, ratings, and data realities | [docs/DOMAIN.md](docs/DOMAIN.md) |
| Confirmed decisions and open questions for this repo | [docs/DECISIONS.md](docs/DECISIONS.md) |
| Experiment log (adopted and rejected hypotheses) | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |

## Code Structure & Readability

Optimize for a human reader understanding the code on the first pass:

- **One clear responsibility per module.** Keep modules small and cohesive with shallow call chains. Introduce subpackages or abstractions only when real code needs them—do not create speculative layers or empty scaffolding.
- **Explicit data contracts.** Make tensor/array shapes, dtypes, coordinate conventions (`raw 1P/2P` vs. `canonical hand`), time units (`ms` vs. `beats`), and missing-value handling explicit at module boundaries.
- **No accumulated experiment flags on `main`.** Do not add feature flags, legacy compatibility shims, or dead branches to core code. Keep only the chosen path on `main`.
- **Style:** PEP 8, 4-space indentation, `snake_case` modules/functions, `PascalCase` classes, `UPPER_SNAKE_CASE` constants, type annotations on public APIs, one statement per line.
- **Comments:** Write code and comments in English. Comment *why* (invariants, non-obvious tradeoffs, domain constraints), not *what* the code already says.
- **Keep docs concise and in sync** with code changes. When a decision changes, update `docs/DECISIONS.md`.

## Git & Commit History

Commit history is a primary deliverable of this repository:

- **One concern per commit.** Strictly keep each commit to a single concern—do not mix formatting, refactors, new features, unrelated docs churn, or experimental code. Split multi-fix worker outputs into separate commits rather than bundling them, aiming for ≤250–300 changed lines per commit where practical.
- **Readable commit messages:** Short imperative subject (`Add canonical hand coordinate transform`, not `misc fixes` or `update`). On every non-trivial commit, always include a concise 2–3 line body explaining *why* the change was made and any key tradeoffs.
- **Branches:**
  - `main`: always clean, tested, and readable; contains only adopted code.
  - `feat/<topic>`: new accepted components or infrastructure.
  - `exp/<hypothesis>`: exploratory models and experiments.
    - If adopted: rewrite/clean up into readable code on `main`, remove superseded paths, record in `docs/DECISIONS.md` and `docs/EXPERIMENTS.md`.
    - If rejected: keep experimental code on the `exp/*` branch (or delete after recording) and add only a concise summary line to `docs/EXPERIMENTS.md` on `main`.
  - `chore/<topic>`: repo maintenance, packaging, docs cleanup.
- **Do not commit** generated artifacts, downloaded data, weights, corpora, `runs/`, or local agent scratch files. Check `git status` and `git diff` before committing.

## Data, Split & Security Rules

- **Seal the `test` split.** Never read or use `test` charts or ratings for training, hyperparameter tuning, feature selection, calibration, or qualitative diagnostics.
- **Group splits by song family.** All difficulties/variants of the same song—and matching BMS originals—must stay in the same split.
- **External datasets are read-only.** Do not write through symlinks or modify shared sibling directories (`../dp_encoder`, `../iidx_data`, `../iidx_dp_production`, `../iidx-dp-difficulty`).
- **No secrets or cloud identifiers.** Never commit API keys, credentials, job URLs, subscriptions, resource groups, or workspace names. Use placeholders such as `<RESOURCE_GROUP>` and `<WORKSPACE>`.
- **Ask before external scraping.** Do not fetch or scrape external chart/rating sites without explicit user approval.

## Modeling & Experiment Discipline

- **Distinguish evidence types:** Always separate (1) game rules, (2) modeling/fingering hypotheses, and (3) empirical results. Never mix reconstruction loss, synthetic benchmark scores, rule-based labels, cross-validation MAE, and human judgments into one claim.
- **Control experiments:** Change one meaningful variable at a time. Record the change, hypothesis, random seeds, dataset fingerprint, and split used in `docs/EXPERIMENTS.md`.
- **Multi-seed verification:** Do not treat a single-seed delta as an improvement. Verify training changes with at least 3 seeds and a matched-step baseline before adopting.
- **Human evaluation honesty:** When a single evaluator judges patterns, scope conclusions to that player's feel rather than universal difficulty/similarity.
- **Preserve core domain information before picking a model:** Keep lane geometry, absolute time (ms) alongside beat coordinates, full hold state (start/active/release + note type), and two-hand alignment accessible so downstream models are not blinded by representation shortcuts.
- **Check prior lessons first:** Before starting a modeling track, skim `docs/GOALS.md` to avoid repeating already-identified blind spots (e.g., BMS skew, scratch blind spots, zero-sum single-vector similarity, peak dilution in long segments).

## Testing & Verification

- Use Python's `unittest` (or update this section if the user chooses `pytest`).
- Core tests must run offline in seconds using **synthetic charts**, with no dependency on external corpora or GPUs.
- Cover edge cases whenever behavior changes: holds spanning crop boundaries, simultaneous release + start, BPM changes, empty/short charts, and 1P/2P coordinate conventions.
- For any masking, target-hiding, or invariance-claiming code, explicitly assert invariance (e.g., changing the masked target does not change the model input).

## Compute

- Reserve local execution for unit tests, data checks, visualization, and brief smoke checks.
- Run heavy training, sweeps, and full-corpus inference on remote GPU compute (e.g., Azure ML with placeholder identifiers) unless the user specifies otherwise.

## Worker Delegation (`dsh` / `deepseek-flash`)

**Default to proactively delegating** bounded subtasks—synthetic unit tests, independent modules, read-only code audits, and narrowly scoped fixes—to **DeepSeek Harness (`dsh --profile headless`)** running `deepseek-flash` via [tools/dsh/run.sh](tools/dsh/run.sh) instead of implementing them inline, without waiting for reminders. It applies lean overlays (`tools/dsh/worker-{off,low,high}.patch.yml`) that disable unused `dsh-base` tools (web, subagents, workflows, todos, goals, skills, jobs) and `session-title-llm`, prune large tool outputs, cap `maxTokens`, and keep full `--json`/stderr logs in `/tmp/dsh-workers/`.

```bash
tools/dsh/run.sh --tier off|low|high --mode read-only|workspace-write \
  "<goal, scope/constraints, verify command, concise summary format>"
```

- **Tiers (default `--tier low --mode read-only`):**
  - `off` (`thinking: disabled`, `maxTokens: 8192`): symbol/path lookups, simple edits, formatting, short summaries.
  - `low` (`reasoningEffort: low`, `maxTokens: 16384`): bounded coding, synthetic unit tests, read-only code review, bug localization.
  - `high` (`reasoningEffort: high`, `maxTokens: 32768`): subtle bugs or multi-file refactors when `low` is insufficient.
- **Options:** `--cwd <dir>`, `--task-file <file>`, `--session-id <id>` (resume without resending context), `--add-dir <abs-dir>` (e.g., common `.git` dir for worktrees), `--log-dir <dir>`. It automatically uses the installed `deepseek-worker` plugin wrapper when present.
- **Good fits:** Read-only exploration/review, isolated bug hunts, synthetic unit tests, and narrowly scoped edits. Parallelize independent subtasks on disjoint files or separate git worktrees.
- **Do not delegate:** Architecture or modeling decisions, `test`-split data handling, remote GPU jobs, trivial 1–2 tool lookups, or recursive calls when already running inside a `dsh` worker.
- **Keep context lean:** Do not read logs of successful runs (`/tmp/dsh-workers/*.jsonl`, `*.stderr.log`); inspect the log tail only if the worker exits non-zero or `reason!=completed`. Ask the worker for a concise final summary.
- **Verify every write:** After a `workspace-write` worker finishes, inspect `git status` and `git diff --stat` and run/verify the key tests directly before accepting the result.
- **Secrets & rules apply:** Never embed API keys or secrets in prompts or logs (`DEEPSEEK_API_KEY` is loaded automatically). All rules in this file—including the sealed `test` split and clean commit/branch rules—apply to workers.

## Codex Escalation & Code Review (`codex`)

Use **Codex CLI** via [tools/codex/run.sh](tools/codex/run.sh) (ChatGPT-authenticated, cross-model OpenAI provider) as an **independent code reviewer** and **high-reasoning escalation worker** complementing `tools/dsh/run.sh`. It enforces `approval_policy="never"` and `--ephemeral` by default, stores full JSONL/stderr logs in `/tmp/codex-workers/`, and prints only the final message plus a one-line summary.

```bash
# Independent read-only code review (default: --uncommitted, --effort medium)
tools/codex/run.sh review --uncommitted
tools/codex/run.sh review --base main --effort high
tools/codex/run.sh review --commit <sha> --effort medium

# Escalation worker (default: --effort medium --mode read-only; pass --mode workspace-write to edit)
tools/codex/run.sh --effort medium --mode read-only \
  "<goal, scope/constraints, verify command, concise summary format>"
```

- **Role split with `dsh`:** Keep routine bounded subtasks (synthetic tests, simple lookups/edits, formatting) on `tools/dsh/run.sh` to preserve Codex usage quota and speed. Escalate to `tools/codex/run.sh` for:
  - **Independent code review** before committing non-trivial changes or merging `feat/*` / `exp/*` into `main`—especially auditing `test`-split sealing, song-family grouping, coordinate/time contracts (`raw 1P/2P` vs. `canonical hand`, `ms` vs. `beats`, hold boundaries), and evidence separation. (For a custom checklist over a specific diff scope, use worker `--mode read-only`, since `codex exec review` disallows combining `--uncommitted`/`--base`/`--commit` with a custom prompt.)
  - **Harder coding or debugging** when `dsh` stalls on subtle numerical/tensor bugs or complex multi-file edits.
- **Effort levels (`--effort`):** `low` (quick sanity check), `medium` (default for commit review and coding), `high` (core model/eval audits and subtle bug hunts).
- **Read-only review guarantee:** `tools/codex/run.sh review` always forces `sandbox_mode="read-only"` so reviews cannot modify repository files.
- **Options:** `--model <model>`, `--cwd <dir>`, `--task-file <file>`, `--log-dir <dir>`; worker mode also supports `--add-dir <abs-dir>`, `--worktree`, `--output-schema <file>`, `--persist`, and `--session-id <id>`.
- **Host execution note:** `codex` requires access to `~/.codex` credentials and OpenAI endpoints, so host agents must invoke `tools/codex/run.sh` outside a network-restricted sandbox while relying on Codex's own internal `read-only` / `workspace-write` sandbox.
- **Same guardrails apply:** Do not read `/tmp/codex-workers/` logs on successful runs; verify `git status`, `git diff --stat`, and key tests after any `workspace-write` run; never delegate architecture/modeling decisions, `test`-split handling, or remote GPU jobs; never embed secrets.

