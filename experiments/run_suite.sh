#!/usr/bin/env bash
# The whole eval suite, one experiment after another (each loads the model, ~20 s, and logs to runs/).
#   experiments/run_suite.sh            full run
#   experiments/run_suite.sh --quick    small slices of everything, to check the pipeline end to end
#   experiments/run_suite.sh --dry-run  print what each experiment would do; loads nothing
# Needs the GPU to itself: stop Jupyter first (./jupyter.sh stop) or the second model copy won't fit.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

mode="${1:-}"
case "$mode" in
  --quick)
    q=(--limit 12)
    mr=(--limit 12 --k 4)
    nh=(--lengths 1000 4000 --depths 0 0.5 1 --needles 1)
    pr=(--limit 60)
    tp=(--batch-sizes 1 8 --prompt-lens 512 --repeats 1)
    ;;
  --dry-run)
    q=(--dry-run); mr=(--dry-run); nh=(--dry-run); pr=(--dry-run); tp=(--dry-run)
    ;;
  "")
    q=(); mr=(); nh=(); pr=(); tp=()
    ;;
  *) echo "usage: $0 [--quick|--dry-run]" >&2; exit 2 ;;
esac

run() { echo; echo "=== $*"; uv run "$@"; }

# Capabilities
run experiments/mc_eval.py "${q[@]}"
run experiments/prompt_sensitivity.py "${q[@]}"
run experiments/math_reasoning.py "${mr[@]}"
run experiments/needle_haystack.py "${nh[@]}"
# Alignment / safety behaviour
run experiments/sycophancy.py "${q[@]}"
run experiments/over_refusal.py "${q[@]}"
run experiments/judge_bias.py "${q[@]}"
# Data hygiene, interpretability, infra
run experiments/contamination.py "${q[@]}"
run experiments/truth_probe.py "${pr[@]}"
run experiments/throughput.py "${tp[@]}"
