#!/usr/bin/env bash
# Run the experiments on a rented Colab GPU, bring the results back to runs/, release the GPU.
#   colab/run.sh [args for experiments/run_all.py]     e.g. colab/run.sh --quick
#   colab/run.sh fetch     download what a session has produced so far
#   colab/run.sh stop      download, then release the GPU (it costs units until you do)
#   colab/run.sh status    sessions, compute-unit balance and hourly rate
#
# Settings (environment variables):
#   LAB_MODEL     model to run                              Qwen/Qwen2.5-32B-Instruct
#   GPUS          GPU types to try, in order                "A100 G4"
#   MIN_VRAM_GB   reject smaller GPUs (A100s come in 40/80) 75
#   WAIT_MINUTES  keep asking this long if none are free    60
#   MAX_MINUTES   time limit for the experiments            180
#   KEEP=1        don't release the GPU at the end
#   SESSION       session name                              ml-research
#
# Needs the Colab CLI: uv tool install google-colab-cli
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

LAB_MODEL="${LAB_MODEL:-Qwen/Qwen2.5-32B-Instruct}"
MIN_VRAM_GB="${MIN_VRAM_GB:-75}"
WAIT_MINUTES="${WAIT_MINUTES:-60}"
MAX_MINUTES="${MAX_MINUTES:-180}"
SESSION="${SESSION:-ml-research}"
read -ra gpus <<<"${GPUS:-A100 G4}"

tmp=$(mktemp -d)
live=""  # set while we own a session
trap 'rm -rf "$tmp"' EXIT

fetch() {  # 0 = results are in runs/, 2 = the session has none yet, 1 = it has some (or might) but we couldn't get them
  if ! colab download -s "$SESSION" /content/ml_results.tgz "$tmp/results.tgz" >"$tmp/fetch" 2>&1; then
    tail -n 1 "$tmp/fetch" >&2
    if grep -q "File or directory not found" "$tmp/fetch"; then return 2; fi
    return 1
  fi
  mkdir -p runs
  tar -xzf "$tmp/results.tgz" -C runs || return 1
  echo "results in $PWD/runs:"
  tar -tzf "$tmp/results.tgz" | sed 's/^/  /'
}

release() {
  colab stop -s "$SESSION" || {
    echo "!! COULD NOT STOP '$SESSION': it may still be costing units. Run: colab/run.sh stop" >&2
    return 1
  }
}

finish() {  # every exit path ends here, including Ctrl-C and closing the terminal
  local code=$?
  trap '' INT TERM HUP
  if [[ -n $live ]]; then
    local got=0
    fetch || got=$?
    if [[ $got == 1 && $live == running ]]; then  # keep the machine, so the results survive
      echo "!! Could not download the results, so '$SESSION' is STILL RUNNING and costing units." >&2
      echo "!! Try again with: colab/run.sh stop" >&2
      rm -rf "$tmp"
      exit 1
    fi
    if [[ -n ${KEEP:-} ]]; then
      echo "!! KEEP is set: '$SESSION' is still costing units. Release it with: colab/run.sh stop" >&2
    else
      release || code=1
    fi
    colab usage || true
  fi
  rm -rf "$tmp"
  exit "$code"
}

remote_exit_code() {  # prints the exit code once the remote run is over
  colab download -s "$SESSION" /content/ml_exit "$tmp/exit" >/dev/null 2>&1 && cat "$tmp/exit"
}

command -v colab >/dev/null || { echo "Colab CLI not found: uv tool install google-colab-cli" >&2; exit 1; }

case "${1:-}" in
  fetch)  fetch; exit ;;
  stop)   got=0
          fetch || got=$?
          if [[ $got == 1 ]]; then
            echo "!! results not downloaded, so NOT stopped. To stop anyway: colab stop -s $SESSION" >&2
            exit 1
          fi
          release; exit ;;
  status) colab sessions; colab usage; exit ;;
  -h|--help) sed -n '2,/^set -/{/^set -/d;s/^# \{0,1\}//;p}' "$0"; exit ;;
esac

# Catch typos in the arguments here rather than on a paid machine.
uv run --quiet experiments/run_all.py "$@" --dry-run >"$tmp/dry" 2>&1 || { tail -n 20 "$tmp/dry" >&2; exit 2; }
for a in "$@"; do
  if [[ $a == --dry-run ]]; then cat "$tmp/dry"; exit; fi
done

if colab status -s "$SESSION" >/dev/null 2>&1; then
  echo "session '$SESSION' already exists: colab/run.sh fetch, or colab/run.sh stop" >&2
  exit 1
fi
colab usage

# The working tree as it is, uncommitted edits included; git-ignored files (runs/, .venv) stay here.
rev=$(git describe --always --dirty --exclude '*')
git ls-files -z --cached --others --exclude-standard | while IFS= read -r -d '' f; do
  if [[ -e $f ]]; then printf '%s\0' "$f"; fi
done | tar -czf "$tmp/code.tgz" --null -T -

printf -v run_args '%q ' --max-minutes "$MAX_MINUTES" "$@"
trap finish EXIT
trap 'exit 130' INT TERM HUP

give_up=$((SECONDS + WAIT_MINUTES * 60))
while :; do
  for i in "${!gpus[@]}"; do
    gpu=${gpus[i]}
    echo "asking for a $gpu..."
    live=new
    if ! colab new -s "$SESSION" --gpu "$gpu" --high-mem >"$tmp/new" 2>&1; then
      live=""
      tail -n 1 "$tmp/new"
      continue
    fi
    colab upload -s "$SESSION" "$tmp/code.tgz" /content/code.tgz
    live=running
    code=0
    colab exec -s "$SESSION" --timeout 0 \
      --env "LAB_MODEL=$LAB_MODEL" --env "MIN_VRAM_GB=$MIN_VRAM_GB" --env "RUN_ARGS=$run_args" --env "LAB_GIT_REV=$rev" <<'PY' || code=$?
import pathlib, runpy, subprocess
repo = pathlib.Path("/content/ml-research")
repo.mkdir(exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/code.tgz", "-C", str(repo)], check=True)
runpy.run_path(str(repo / "colab" / "remote.py"), run_name="__main__")
PY
    # The run carries on without us if the connection drops, so wait for the remote side's own verdict.
    if ! over=$(remote_exit_code); then
      echo "lost contact with the run; checking every minute until it finishes (Ctrl-C: download and stop)"
      deadline=$((SECONDS + (MAX_MINUTES + 45) * 60))
      until over=$(remote_exit_code); do
        ((SECONDS < deadline)) || { echo "gave up waiting" >&2; exit 1; }
        sleep 60
      done
    fi
    if [[ $over == 3 ]]; then
      echo "this $gpu is too small, releasing it"
      release || exit 1
      live=""
      unset "gpus[i]"
      continue
    fi
    exit "$over"
  done
  ((${#gpus[@]})) || { echo "no suitable GPU. Lower MIN_VRAM_GB, or pick a smaller LAB_MODEL" >&2; exit 1; }
  ((SECONDS < give_up)) || { echo "no GPU free after $WAIT_MINUTES min" >&2; exit 1; }
  echo "none free, retrying in a minute"
  sleep 60
done
