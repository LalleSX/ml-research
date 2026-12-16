#!/usr/bin/env bash
# JupyterLab for the lab, running detached so it survives closing the terminal.
#   ./jupyter.sh          start (or reuse) the server and print its URL
#   ./jupyter.sh open     same, then open it in the browser
#   ./jupyter.sh stop     stop it (frees the model's VRAM)
#   ./jupyter.sh log      follow the server log
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PORT="${PORT:-8888}"
LOG="${XDG_STATE_HOME:-$HOME/.local/state}/ml-research/jupyter.log"
mkdir -p "$(dirname "$LOG")"

url() {  # URL of a running server rooted in this directory, if any
  uv run --quiet jupyter server list --json 2>/dev/null | uv run --quiet python -c '
import json, sys, os
for line in sys.stdin:
    s = json.loads(line)
    if os.path.realpath(s["root_dir"]) == os.path.realpath(sys.argv[1]):
        print(s["url"] + "lab?token=" + s["token"]); break' "$PWD" || true
}

start() {
  u=$(url)
  if [[ -z $u ]]; then
    setsid nohup uv run jupyter lab --no-browser --port="$PORT" --ServerApp.root_dir="$PWD" --MappingKernelManager.default_kernel_name=ml-research >"$LOG" 2>&1 < /dev/null &
    for _ in $(seq 60); do sleep 0.5; u=$(url); [[ -n $u ]] && break; done
    [[ -n $u ]] || { echo "server did not come up; see $LOG" >&2; exit 1; }
  fi
  echo "$u"
}

case "${1:-start}" in
  start) start ;;
  open)  u=$(start); echo "$u"; xdg-open "$u" >/dev/null 2>&1 & ;;
  stop)  p=$(url | sed -E 's#.*:([0-9]+)/.*#\1#'); [[ -n $p ]] && uv run --quiet jupyter server stop "$p" || echo "not running" ;;
  log)   tail -f "$LOG" ;;
  *)     sed -n 2,7p "$0"; exit 1 ;;
esac
