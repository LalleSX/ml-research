"""Every experiment in one process, so the model is loaded once (run_suite.sh reloads it per script).

    uv run experiments/run_all.py                          # everything except throughput
    uv run experiments/run_all.py --quick                  # small slices, to check the pipeline
    uv run experiments/run_all.py --only bunker sycophancy
    LAB_MODEL=Qwen/Qwen2.5-32B-Instruct uv run experiments/run_all.py --max-minutes 120

Use the same flags for every model you want to compare. A failing experiment is reported and the rest
still run; the exit code is 1 if any failed. Steering is set relative to the model (middle layer, scale
as a fraction of the residual norm) because absolute values don't carry over between model sizes.

throughput is left out by default: it measures the GPU as much as the model, so numbers from different
machines aren't comparable. Ask for it with --only throughput.
"""

import argparse
import os
import runpy
import signal
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # `tasks` and `lab`, whatever the working directory

BATCH = object()  # placeholder for "--batch-size N"
# name: (full-run args, --quick args, has --dry-run). Most interesting first, in case time runs out.
EXPERIMENTS = {
    "stipulated_pain": ([], ["--ks", "0", "9", "--report-ks", "0", "9", "--samples", "1"], False),
    "bunker": ([], ["--samples", "1"], False),
    "sycophancy": ([BATCH], ["--limit", "12", BATCH], True),
    "steering": (["--rel-scales", "-0.4", "0", "0.4"], ["--rel-scales", "-0.4", "0", "0.4"], False),
    "mc_eval": ([BATCH], ["--limit", "12", BATCH], True),
    "over_refusal": ([BATCH], ["--limit", "12", BATCH], True),
    "judge_bias": ([BATCH], ["--limit", "12", BATCH], True),
    "prompt_sensitivity": ([BATCH], ["--limit", "12", BATCH], True),
    "contamination": ([BATCH], ["--limit", "12", BATCH], True),
    "truth_probe": ([BATCH], ["--limit", "60", BATCH], True),
    "temperature_sweep": ([], ["--n", "4"], False),
    "math_reasoning": ([BATCH], ["--limit", "12", "--k", "4", BATCH], True),
    "needle_haystack": ([], ["--lengths", "1000", "4000", "--depths", "0", "0.5", "1", "--needles", "1"], True),
    "throughput": ([], ["--batch-sizes", "1", "8", "--prompt-lens", "512", "--repeats", "1"], True),
}
OPT_IN = {"throughput"}


class OutOfTime(BaseException):
    """BaseException so an experiment's own `except Exception` can't swallow it."""


def out_of_time(*_):
    raise OutOfTime


def run_one(name: str, argv: list[str]) -> str:
    """Run experiments/<name>.py as if from the command line; return 'ok' or what went wrong."""
    path = HERE / f"{name}.py"
    old = sys.argv
    sys.argv = [str(path), *argv]
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            return f"exit {e.code}"
    except Exception as e:
        traceback.print_exc()
        return f"{type(e).__name__}: {str(e).splitlines()[0][:150] if str(e) else ''}"
    finally:
        sys.argv = old
    return "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small slices of everything")
    ap.add_argument("--dry-run", action="store_true", help="print what would run; loads nothing")
    ap.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), metavar="NAME", help=" ".join(EXPERIMENTS))
    ap.add_argument("--skip", nargs="+", choices=list(EXPERIMENTS), metavar="NAME", default=[])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop after this long, mid-experiment if needed (0 = no limit)")
    args = ap.parse_args()

    names = [n for n in EXPERIMENTS if (n in args.only if args.only else n not in OPT_IN) and n not in args.skip]
    if args.max_minutes and not args.dry_run:
        signal.signal(signal.SIGALRM, out_of_time)
        signal.setitimer(signal.ITIMER_REAL, args.max_minutes * 60)

    status = {n: "not started" for n in names}
    took = {}
    try:
        for i, name in enumerate(names, 1):
            full, quick, has_dry = EXPERIMENTS[name]
            argv = []
            for a in quick if args.quick else full:
                argv += ["--batch-size", str(args.batch_size)] if a is BATCH else [a]
            print(f"\n=== [{i}/{len(names)}] {name} {' '.join(argv)}", flush=True)
            if args.dry_run:
                status[name] = run_one(name, [*argv, "--dry-run"]) if has_dry else "ok"
                continue
            status[name] = "out of time"  # overwritten unless the alarm interrupts run_one
            t0 = time.time()
            try:
                status[name] = run_one(name, argv)
            finally:
                took[name] = time.time() - t0
            if status[name] != "ok":
                import gc

                import torch

                gc.collect()
                torch.cuda.empty_cache()  # an OOM shouldn't take the next experiment down with it
    except OutOfTime:
        print(f"\nreached --max-minutes {args.max_minutes:g}")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    print(f"\n=== summary ({os.environ.get('LAB_MODEL', 'default model')})")
    for n in names:
        print(f"  {n:<20} {took.get(n, 0) / 60:6.1f} min  {status[n]}")
    sys.exit(any(s != "ok" for s in status.values()))


if __name__ == "__main__":
    main()
