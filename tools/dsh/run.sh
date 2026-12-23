#!/usr/bin/env bash
# Context- and cost-efficient DeepSeek headless worker launcher for this repo.
# Keeps NDJSON events, tool output, and diagnostics on disk and prints only the
# final answer plus a one-line token/cost summary.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_DSH_WRAPPER="$HOME/.gemini/config/plugins/deepseek-worker/scripts/dsh-worker.sh"

TIER="low"
MODE="read-only"
CWD="$REPO_ROOT"
SESSION_ID=""
TASK_FILE=""
LOG_DIR="${DSH_LOG_DIR:-/tmp/dsh-workers}"
ADD_DIRS=()
POSITIONAL=()

usage() {
  cat <<'EOF'
Usage: tools/dsh/run.sh [options] [task]

Options:
  --tier off|low|high              Reasoning tier (default: low)
  --mode read-only|workspace-write Permission preset (default: read-only)
  --cwd <dir>                      Workspace root (default: repo root)
  --session-id <id>                Resume an existing session (same cwd/options)
  --add-dir <abs-dir>              Extra writable dir (repeatable)
  --task-file <file>               Read task prompt from file
  --log-dir <dir>                  Directory for jsonl/stderr logs (/tmp/dsh-workers)
  -h, --help                       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier)
      TIER="$2"
      shift 2
      ;;
    --mode)
      MODE="$2"
      shift 2
      ;;
    --cwd)
      CWD="$2"
      shift 2
      ;;
    --session-id)
      SESSION_ID="$2"
      shift 2
      ;;
    --add-dir)
      ADD_DIRS+=("$2")
      shift 2
      ;;
    --task-file)
      TASK_FILE="$2"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="$2"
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
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

case "$TIER" in
  off|low|high)
    PATCH_FILE="$SCRIPT_DIR/worker-${TIER}.patch.yml"
    ;;
  *)
    echo "tools/dsh/run.sh: invalid --tier '$TIER' (expected off|low|high)" >&2
    exit 2
    ;;
esac

case "$MODE" in
  read-only|workspace-write)
    ;;
  *)
    echo "tools/dsh/run.sh: invalid --mode '$MODE' (expected read-only|workspace-write)" >&2
    exit 2
    ;;
esac

mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)_$$"
JSONL_LOG="$LOG_DIR/${STAMP}_${TIER}.jsonl"
STDERR_LOG="$LOG_DIR/${STAMP}_${TIER}.stderr.log"

DSH_ARGS=(
  --patch "$PATCH_FILE"
  --permission-mode "$MODE"
  --approval-policy never
  --json
)

if [[ -n "$SESSION_ID" ]]; then
  DSH_ARGS+=(--session-id "$SESSION_ID")
fi

for dir in "${ADD_DIRS[@]}"; do
  DSH_ARGS+=(--add-dir "$dir")
done

if [[ -n "$TASK_FILE" ]]; then
  DSH_ARGS+=(-)
elif [[ ${#POSITIONAL[@]} -gt 0 ]]; then
  DSH_ARGS+=("${POSITIONAL[*]}")
else
  DSH_ARGS+=(-)
fi

run_dsh() {
  if [[ -x "$DEFAULT_DSH_WRAPPER" || -f "$DEFAULT_DSH_WRAPPER" ]]; then
    bash "$DEFAULT_DSH_WRAPPER" --cwd "$CWD" --stderr-log "$STDERR_LOG" "${DSH_ARGS[@]}"
    return
  fi

  if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
    local key_file="${DEEPSEEK_API_KEY_FILE:-$HOME/.config/deepseek/api_key}"
    if [[ -f "$key_file" ]]; then
      DEEPSEEK_API_KEY="$(tr -d '\r\n' < "$key_file")"
      export DEEPSEEK_API_KEY
    fi
  fi

  local dsh_cmd=()
  if [[ -n "${DSH_BIN:-}" && -x "$DSH_BIN" ]]; then
    dsh_cmd=("$DSH_BIN")
  elif command -v dsh >/dev/null 2>&1; then
    dsh_cmd=("$(command -v dsh)")
  else
    local cached=""
    for candidate in "$HOME"/.npm/_npx/*/node_modules/.bin/dsh; do
      if [[ -x "$candidate" ]]; then
        cached="$candidate"
      fi
    done
    if [[ -n "$cached" ]]; then
      dsh_cmd=("$cached")
    elif command -v npx >/dev/null 2>&1; then
      dsh_cmd=("npx" "--yes" "@deepseek-ai/dsh")
    else
      echo "tools/dsh/run.sh: could not find dsh or npx" >&2
      exit 127
    fi
  fi

  (cd "$CWD" && "${dsh_cmd[@]}" --profile headless "${DSH_ARGS[@]}" 2>"$STDERR_LOG")
}

set +e
if [[ -n "$TASK_FILE" ]]; then
  run_dsh < "$TASK_FILE" > "$JSONL_LOG"
else
  run_dsh > "$JSONL_LOG"
fi
RC=$?
set -e

python3 - "$JSONL_LOG" "$STDERR_LOG" "$RC" "$TIER" <<'PY'
import json
import sys
from datetime import datetime, timezone

jsonl_path, stderr_path, rc_str, tier = sys.argv[1:5]
rc = int(rc_str)

session_id = "unknown"
reason_kind = "none"
final_text = ""
error_msg = ""
steps = 0
in_miss = 0
cache_hit = 0
out_tok = 0
reasoning_tok = 0

try:
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            etype = ev.get("type")
            if etype == "session":
                session_id = ev.get("sessionId") or session_id
            elif etype == "status" and ev.get("phase") == "step_end":
                steps += 1
                usage = ev.get("usage") or {}
                in_miss += usage.get("inputTokens", 0)
                cache_hit += usage.get("cacheReadTokens", 0)
                out_tok += usage.get("outputTokens", 0)
                reasoning_tok += usage.get("reasoningTokens", 0)
            elif etype == "final":
                reason = ev.get("reason")
                if isinstance(reason, dict):
                    reason_kind = reason.get("kind", "unknown")
                elif reason is not None:
                    reason_kind = str(reason)
                final_text = ev.get("text", "")
            elif etype == "error":
                error_msg = ev.get("message", "")
except Exception as exc:
    error_msg = f"failed to parse {jsonl_path}: {exc}"

# DeepSeek-V4.1-Flash rates (USD per 1M tokens).
# Peak: Mon-Fri 01:00-04:00 & 06:00-10:00 UTC. Off-peak is half.
now = datetime.now(timezone.utc)
is_weekday = now.weekday() < 5
is_peak = is_weekday and (1 <= now.hour < 4 or 6 <= now.hour < 10)
mult = 1.0 if is_peak else 0.5
est_usd = (in_miss * 0.30 + cache_hit * 0.006 + out_tok * 1.20) * mult / 1_000_000
window = "peak" if is_peak else "off-peak"

if final_text:
    print(final_text.rstrip())
if rc != 0 or reason_kind != "completed":
    if error_msg:
        print(f"dsh-error: {error_msg}", file=sys.stderr)
    print(f"stderr_log={stderr_path}", file=sys.stderr)

print(
    f"[dsh] session={session_id} tier={tier} rc={rc} reason={reason_kind} "
    f"steps={steps} in_miss={in_miss} cache_hit={cache_hit} out={out_tok} "
    f"reasoning={reasoning_tok} est_usd={est_usd:.6f} ({window}) log={jsonl_path}",
    file=sys.stderr,
)
PY

exit "$RC"
