#!/usr/bin/env bash
# Context-efficient Codex CLI worker and read-only code reviewer launcher.
# Keeps JSONL events, intermediate command output, and stderr on disk and prints
# only the final answer plus a one-line usage/status summary.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SUBCOMMAND="worker"
if [[ "${1:-}" == "review" ]]; then
  SUBCOMMAND="review"
  shift
fi

EFFORT="medium"
MODE="read-only"
MODE_EXPLICIT=0
MODEL=""
CWD="$REPO_ROOT"
SESSION_ID=""
PERSIST=0
WORKTREE=0
OUTPUT_SCHEMA=""
TASK_FILE=""
LOG_DIR="${CODEX_LOG_DIR:-/tmp/codex-workers}"
ADD_DIRS=()

# Review-specific options.
REVIEW_UNCOMMITTED=0
REVIEW_BASE=""
REVIEW_COMMIT=""
REVIEW_TITLE=""

POSITIONAL=()

usage() {
  cat <<'EOF'
Usage:
  tools/codex/run.sh [options] [task]
  tools/codex/run.sh review [review-options] [prompt]

Worker options:
  --effort low|medium|high         Reasoning effort (default: medium)
  --mode read-only|workspace-write Sandbox mode (default: read-only)
  --model <model>                  Override default Codex model
  --cwd <dir>                      Workspace root (default: repo root)
  --add-dir <abs-dir>              Extra writable dir (repeatable)
  --worktree                       Run worker in a managed Git worktree
  --persist                        Persist session to disk (for later --session-id)
  --session-id <id>                Resume a persisted Codex session
  --output-schema <file>           JSON Schema file for final output
  --task-file <file>               Read task prompt from file
  --log-dir <dir>                  Directory for jsonl/stderr logs (/tmp/codex-workers)
  -h, --help                       Show this help

Review options (always enforces read-only sandbox):
  --uncommitted                    Review staged, unstaged, and untracked changes
  --base <branch>                  Review changes against base branch
  --commit <sha>                   Review changes introduced by a commit
  --title <title>                  Optional commit title in review summary
  --effort low|medium|high         Reasoning effort (default: medium)
  --model <model>                  Override default Codex model
  --cwd <dir>                      Workspace root (default: repo root)
  --task-file <file>               Read custom review prompt from file (without scope flags)
  --log-dir <dir>                  Directory for jsonl/stderr logs (/tmp/codex-workers)
EOF
}

require_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "$remaining" -lt 2 ]]; then
    echo "tools/codex/run.sh: option '$opt' requires a value" >&2
    exit 2
  fi
}

abs_existing_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "tools/codex/run.sh: file not found: '$path'" >&2
    exit 2
  fi
  local dir
  dir="$(cd "$(dirname "$path")" && pwd)"
  printf '%s/%s\n' "$dir" "$(basename "$path")"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --effort)
      require_arg "$1" "$#"
      EFFORT="$2"
      shift 2
      ;;
    --mode)
      require_arg "$1" "$#"
      MODE="$2"
      MODE_EXPLICIT=1
      shift 2
      ;;
    --model)
      require_arg "$1" "$#"
      MODEL="$2"
      shift 2
      ;;
    --cwd)
      require_arg "$1" "$#"
      CWD="$2"
      shift 2
      ;;
    --add-dir)
      require_arg "$1" "$#"
      ADD_DIRS+=("$2")
      shift 2
      ;;
    --worktree)
      WORKTREE=1
      shift
      ;;
    --persist)
      PERSIST=1
      shift
      ;;
    --session-id)
      require_arg "$1" "$#"
      SESSION_ID="$2"
      shift 2
      ;;
    --output-schema)
      require_arg "$1" "$#"
      OUTPUT_SCHEMA="$2"
      shift 2
      ;;
    --task-file)
      require_arg "$1" "$#"
      TASK_FILE="$2"
      shift 2
      ;;
    --log-dir)
      require_arg "$1" "$#"
      LOG_DIR="$2"
      shift 2
      ;;
    --uncommitted)
      REVIEW_UNCOMMITTED=1
      shift
      ;;
    --base)
      require_arg "$1" "$#"
      REVIEW_BASE="$2"
      shift 2
      ;;
    --commit)
      require_arg "$1" "$#"
      REVIEW_COMMIT="$2"
      shift 2
      ;;
    --title)
      require_arg "$1" "$#"
      REVIEW_TITLE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      POSITIONAL+=("$@")
      break
      ;;
    -*)
      echo "tools/codex/run.sh: unknown option '$1'" >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

case "$EFFORT" in
  low|medium|high)
    ;;
  *)
    echo "tools/codex/run.sh: invalid --effort '$EFFORT' (expected low|medium|high)" >&2
    exit 2
    ;;
esac

case "$MODE" in
  read-only|workspace-write)
    ;;
  *)
    echo "tools/codex/run.sh: invalid --mode '$MODE' (expected read-only|workspace-write)" >&2
    exit 2
    ;;
esac

HAS_PROMPT=0
if [[ -n "$TASK_FILE" || ${#POSITIONAL[@]} -gt 0 ]]; then
  HAS_PROMPT=1
fi

REVIEW_SCOPE_COUNT=0
if [[ "$REVIEW_UNCOMMITTED" -eq 1 ]]; then
  REVIEW_SCOPE_COUNT=$((REVIEW_SCOPE_COUNT + 1))
fi
if [[ -n "$REVIEW_BASE" ]]; then
  REVIEW_SCOPE_COUNT=$((REVIEW_SCOPE_COUNT + 1))
fi
if [[ -n "$REVIEW_COMMIT" ]]; then
  REVIEW_SCOPE_COUNT=$((REVIEW_SCOPE_COUNT + 1))
fi

if [[ "$SUBCOMMAND" == "review" ]]; then
  if [[ "$MODE_EXPLICIT" -eq 1 && "$MODE" != "read-only" ]]; then
    echo "tools/codex/run.sh: review mode enforces read-only sandbox (cannot set --mode '$MODE')" >&2
    exit 2
  fi
  MODE="read-only"
  if [[ -n "$SESSION_ID" || "$WORKTREE" -eq 1 || "$PERSIST" -eq 1 || -n "$OUTPUT_SCHEMA" || ${#ADD_DIRS[@]} -gt 0 ]]; then
    echo "tools/codex/run.sh: review mode does not support --session-id, --persist, --worktree, --output-schema, or --add-dir" >&2
    exit 2
  fi
  if [[ "$REVIEW_SCOPE_COUNT" -gt 1 ]]; then
    echo "tools/codex/run.sh: specify at most one of --uncommitted, --base, or --commit" >&2
    exit 2
  fi
  if [[ "$REVIEW_SCOPE_COUNT" -gt 0 && "$HAS_PROMPT" -eq 1 ]]; then
    echo "tools/codex/run.sh: codex exec review does not allow combining --uncommitted/--base/--commit with a custom prompt; use worker mode (--mode read-only) for custom checklist reviews" >&2
    exit 2
  fi
else
  if [[ "$REVIEW_SCOPE_COUNT" -gt 0 || -n "$REVIEW_TITLE" ]]; then
    echo "tools/codex/run.sh: --uncommitted/--base/--commit/--title require the 'review' subcommand" >&2
    exit 2
  fi
  if [[ -n "$SESSION_ID" && ( "$WORKTREE" -eq 1 || ${#ADD_DIRS[@]} -gt 0 ) ]]; then
    echo "tools/codex/run.sh: --session-id resume does not support --worktree or --add-dir" >&2
    exit 2
  fi
fi

if [[ ! -d "$CWD" ]]; then
  echo "tools/codex/run.sh: directory not found: '$CWD'" >&2
  exit 2
fi
CWD="$(cd "$CWD" && pwd)"

if [[ -n "$TASK_FILE" ]]; then
  TASK_FILE="$(abs_existing_file "$TASK_FILE")"
fi
if [[ -n "$OUTPUT_SCHEMA" ]]; then
  OUTPUT_SCHEMA="$(abs_existing_file "$OUTPUT_SCHEMA")"
fi

CODEX_BIN="${CODEX_BIN:-$(command -v codex || true)}"
if [[ -z "$CODEX_BIN" || ! -x "$CODEX_BIN" ]]; then
  echo "tools/codex/run.sh: could not find executable 'codex' in PATH" >&2
  exit 127
fi

# Resolve LOG_DIR to an absolute path so -o and redirects agree even when --cwd changes directories.
mkdir -p "$LOG_DIR"
LOG_DIR="$(cd "$LOG_DIR" && pwd)"

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
LABEL="${SUBCOMMAND}_${EFFORT}"
JSONL_LOG="$LOG_DIR/${STAMP}_${LABEL}.jsonl"
STDERR_LOG="$LOG_DIR/${STAMP}_${LABEL}.stderr.log"
LAST_MSG_LOG="$LOG_DIR/${STAMP}_${LABEL}.last.txt"

CODEX_ARGS=(exec)

if [[ "$SUBCOMMAND" == "review" ]]; then
  CODEX_ARGS+=(
    review
    -c 'sandbox_mode="read-only"'
    -c 'approval_policy="never"'
    --ephemeral
    --effort "$EFFORT"
    --json
    -o "$LAST_MSG_LOG"
  )
  if [[ -n "$MODEL" ]]; then
    CODEX_ARGS+=(--model "$MODEL")
  fi
  if [[ "$REVIEW_UNCOMMITTED" -eq 1 ]]; then
    CODEX_ARGS+=(--uncommitted)
  fi
  if [[ -n "$REVIEW_BASE" ]]; then
    CODEX_ARGS+=(--base "$REVIEW_BASE")
  fi
  if [[ -n "$REVIEW_COMMIT" ]]; then
    CODEX_ARGS+=(--commit "$REVIEW_COMMIT")
  fi
  if [[ -n "$REVIEW_TITLE" ]]; then
    CODEX_ARGS+=(--title "$REVIEW_TITLE")
  fi
  # Default to reviewing uncommitted changes when no scope or prompt is given.
  if [[ "$REVIEW_SCOPE_COUNT" -eq 0 && "$HAS_PROMPT" -eq 0 ]]; then
    CODEX_ARGS+=(--uncommitted)
  fi
  if [[ -n "$TASK_FILE" ]]; then
    CODEX_ARGS+=(-)
  elif [[ ${#POSITIONAL[@]} -gt 0 ]]; then
    CODEX_ARGS+=("${POSITIONAL[*]}")
  fi
elif [[ -n "$SESSION_ID" ]]; then
  CODEX_ARGS+=(
    resume
    -c "sandbox_mode=\"$MODE\""
    -c 'approval_policy="never"'
    --effort "$EFFORT"
    --json
    -o "$LAST_MSG_LOG"
  )
  if [[ -n "$MODEL" ]]; then
    CODEX_ARGS+=(--model "$MODEL")
  fi
  if [[ -n "$OUTPUT_SCHEMA" ]]; then
    CODEX_ARGS+=(--output-schema "$OUTPUT_SCHEMA")
  fi
  CODEX_ARGS+=("$SESSION_ID")
  if [[ -n "$TASK_FILE" ]]; then
    CODEX_ARGS+=(-)
  elif [[ ${#POSITIONAL[@]} -gt 0 ]]; then
    CODEX_ARGS+=("${POSITIONAL[*]}")
  else
    CODEX_ARGS+=(-)
  fi
else
  CODEX_ARGS+=(
    -s "$MODE"
    -c 'approval_policy="never"'
    --effort "$EFFORT"
    --json
    -o "$LAST_MSG_LOG"
  )
  if [[ "$PERSIST" -eq 0 ]]; then
    CODEX_ARGS+=(--ephemeral)
  fi
  if [[ -n "$MODEL" ]]; then
    CODEX_ARGS+=(--model "$MODEL")
  fi
  if [[ "$WORKTREE" -eq 1 ]]; then
    CODEX_ARGS+=(--worktree)
  fi
  if [[ -n "$OUTPUT_SCHEMA" ]]; then
    CODEX_ARGS+=(--output-schema "$OUTPUT_SCHEMA")
  fi
  for dir in "${ADD_DIRS[@]}"; do
    CODEX_ARGS+=(--add-dir "$dir")
  done
  if [[ -n "$TASK_FILE" ]]; then
    CODEX_ARGS+=(-)
  elif [[ ${#POSITIONAL[@]} -gt 0 ]]; then
    CODEX_ARGS+=("${POSITIONAL[*]}")
  else
    CODEX_ARGS+=(-)
  fi
fi

set +e
if [[ -n "$TASK_FILE" ]]; then
  (cd "$CWD" && "$CODEX_BIN" "${CODEX_ARGS[@]}" < "$TASK_FILE" > "$JSONL_LOG" 2> "$STDERR_LOG")
else
  (cd "$CWD" && "$CODEX_BIN" "${CODEX_ARGS[@]}" > "$JSONL_LOG" 2> "$STDERR_LOG")
fi
RC=$?
set -e

python3 - "$JSONL_LOG" "$STDERR_LOG" "$LAST_MSG_LOG" "$RC" "$SUBCOMMAND" "$MODE" "$EFFORT" <<'PY'
import json
import os
import sys

jsonl_path, stderr_path, last_msg_path, rc_str, subcmd, mode, effort = sys.argv[1:8]
rc = int(rc_str)

thread_id = "unknown"
status = "completed" if rc == 0 else "failed"
final_text = ""
error_msg = ""
cmd_count = 0
in_tok = 0
cached_tok = 0
out_tok = 0
reasoning_tok = 0

try:
    with open(jsonl_path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = ev.get("type")
            if etype == "thread.started":
                thread_id = ev.get("thread_id") or thread_id
            elif etype == "item.completed":
                item = ev.get("item") or {}
                itype = item.get("type")
                if itype == "agent_message" and item.get("text"):
                    final_text = item["text"]
                elif itype == "command_execution":
                    cmd_count += 1
            elif etype == "turn.completed":
                status = "completed"
                usage = ev.get("usage") or {}
                in_tok += usage.get("input_tokens", 0)
                cached_tok += usage.get("cached_input_tokens", 0)
                out_tok += usage.get("output_tokens", 0)
                reasoning_tok += usage.get("reasoning_output_tokens", 0)
            elif etype in {"turn.failed", "error"}:
                status = "failed"
                err = ev.get("error")
                if isinstance(err, dict):
                    error_msg = err.get("message") or str(err)
                else:
                    error_msg = ev.get("message") or str(err or etype)
except Exception as exc:
    status = "parse_error"
    error_msg = f"failed to parse {jsonl_path}: {exc}"

if os.path.isfile(last_msg_path):
    with open(last_msg_path, encoding="utf-8") as f:
        disk_msg = f.read().strip()
    if disk_msg:
        final_text = disk_msg

if final_text:
    print(final_text.rstrip())

if rc != 0 or status != "completed":
    if error_msg:
        print(f"codex-error: {error_msg}", file=sys.stderr)
    elif os.path.isfile(stderr_path):
        with open(stderr_path, encoding="utf-8") as f:
            tail = [ln.rstrip() for ln in f if ln.strip()][-5:]
        if tail:
            print("codex-stderr: " + " | ".join(tail), file=sys.stderr)
    print(f"stderr_log={stderr_path}", file=sys.stderr)

print(
    f"[codex] kind={subcmd} mode={mode} effort={effort} session={thread_id} "
    f"rc={rc} status={status} cmds={cmd_count} in={in_tok} cached={cached_tok} "
    f"out={out_tok} reasoning={reasoning_tok} log={jsonl_path}",
    file=sys.stderr,
)
PY

exit "$RC"
