#!/usr/bin/env bash
# Control script for Inkling-2-Small Bare-Metal Metal 4.1 + NAX + Block-8 DSpark Engine (Single-Mac).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${INK2_HOST:-0.0.0.0}}"
PORT="${PORT:-${INK2_PORT:-8116}}"
if [[ -n "${MODEL_DIR:-${INK2_MODEL_DIR:-}}" ]]; then
  MODEL_DIR="${MODEL_DIR:-$INK2_MODEL_DIR}"
elif [[ -d "$HOME/apps/ai/models/thinking-machines/Inkling-2-Small" ]]; then
  MODEL_DIR="$HOME/apps/ai/models/thinking-machines/Inkling-2-Small"
else
  MODEL_DIR="$HOME/models/thinkingmachines/Inkling-2-Small"
fi
MODEL_ID="${MODEL_ID:-${INK2_MODEL_ID:-Inkling-2-Small}}"
DRAFT_K="${DRAFT_K:-${INK2_DRAFT_K:-7}}"
NO_DSPARK="${INK2_NO_DSPARK:-0}"
BF16_HEAD="${INK2_BF16_HEAD:-0}"
USE_PYTHON="${INK2_USE_PYTHON:-0}"
PYTHON_BIN="${INK2_PYTHON:-${DIR}/.venv/bin/python}"

usage() {
  cat <<EOF
Usage: $0 {start|stop|restart|status} [options]

Commands:
  start       Start the inkling2-small-metal HTTP server in the background
  stop        Stop the running server
  restart     Stop and start the server
  status      Show server status

Options:
  --model PATH        Path to Inkling-2-Small model directory (default: \$MODEL_DIR or \$HOME/models/thinkingmachines/Inkling-2-Small)
  --model-id ID       Model ID advertised by /v1/models (default: $MODEL_ID)
  --host ADDR         Bind address (default: $HOST)
  --port PORT         HTTP listen port (default: $PORT)
  --draft-k N         DSpark max draft depth K (default: $DRAFT_K)
  --no-dspark         Disable DSpark speculative decoding (pure AR)
  --bf16-head         Use BF16 draft head instead of Q4_0 draft head
  -h, --help          Show this help message

Environment variables:
  MODEL_DIR / INK2_MODEL_DIR   Model directory path
  HOST / INK2_HOST             Bind address (default: 0.0.0.0)
  PORT / INK2_PORT             HTTP listen port (default: 8116)
  MODEL_ID / INK2_MODEL_ID     Advertised model ID (default: Inkling-2-Small)
  DRAFT_K / INK2_DRAFT_K       DSpark draft depth K (default: 7)
  INK2_NO_DSPARK               Set 1 to disable DSpark
  INK2_BF16_HEAD               Set 1 to use BF16 draft head
EOF
}

cmd="${1:-start}"
if [[ "$cmd" == "-h" || "$cmd" == "--help" || "$cmd" == "help" ]]; then
  usage
  exit 0
fi
if [[ $# -gt 0 ]]; then
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|--model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --draft-k) DRAFT_K="$2"; shift 2 ;;
    --no-dspark) NO_DSPARK=1; shift ;;
    --bf16-head) BF16_HEAD=1; shift ;;
    --python) USE_PYTHON=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "inkling2-small-metal already running at ${URL}"; return 0; fi
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory not found: $MODEL_DIR" >&2
    echo "Set MODEL_DIR or pass --model /path/to/Inkling-2-Small" >&2
    return 1
  fi
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Creating .venv with uv..."
    (cd "$DIR" && uv sync)
  fi
  if [[ ! -f "$DIR/build/inkling2-http" || ! -f "$DIR/build/libinkling2_small_metal.dylib" || ! -f "$DIR/build/inkling2_small.metallib" ]]; then
    (cd "$DIR" && make -j4)
  fi
  extra_args=()
  [[ "$NO_DSPARK" == "1" ]] && extra_args+=(--no-dspark)
  [[ "$BF16_HEAD" == "1" ]] && extra_args+=(--bf16-head)
  if [[ "$USE_PYTHON" == "1" ]]; then
    nohup "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --model-id "$MODEL_ID" \
      --draft-k "$DRAFT_K" \
      ${extra_args[@]+"${extra_args[@]}"} \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    if [[ "${INK2_CAFFEINATE:-1}" == "1" ]] && command -v caffeinate >/dev/null 2>&1; then
      nohup caffeinate -dims "$DIR/build/inkling2-http" \
        --host "$HOST" --port "$PORT" \
        --model-dir "$MODEL_DIR" \
        --model-id "$MODEL_ID" \
        --draft-k "$DRAFT_K" \
        --repo-dir "$DIR" \
        --python "$PYTHON_BIN" \
        ${extra_args[@]+"${extra_args[@]}"} \
        </dev/null >>"$LOG_FILE" 2>&1 &
    else
      nohup "$DIR/build/inkling2-http" \
        --host "$HOST" --port "$PORT" \
        --model-dir "$MODEL_DIR" \
        --model-id "$MODEL_ID" \
        --draft-k "$DRAFT_K" \
        --repo-dir "$DIR" \
        --python "$PYTHON_BIN" \
        ${extra_args[@]+"${extra_args[@]}"} \
        </dev/null >>"$LOG_FILE" 2>&1 &
    fi
  fi
  echo $! >"$PID_FILE"
  for _ in $(seq 1 240); do
    if url_ready; then echo "inkling2-small-metal ready at ${URL}"; return 0; fi
    sleep 0.5
  done
  echo "ERROR: inkling2-small-metal did not become ready on ${URL}" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$cmd" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 2; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  *) usage >&2; exit 2 ;;
esac
