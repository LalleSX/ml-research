"""How does sampling temperature change answer diversity?

    uv run experiments/temperature_sweep.py --prompt "Name a random animal." --n 16
"""

import argparse
from collections import Counter

from lab import load, log_run, sample_n

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="Name one random animal. Reply with just the animal.")
ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.3, 0.7, 1.0, 1.5])
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--max-new-tokens", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

lm = load()
results = {}
for t in args.temps:
    outs = [o.strip() for o in sample_n(lm, args.prompt, n=args.n, temperature=t, max_new_tokens=args.max_new_tokens, seed=args.seed)]
    counts = Counter(outs)
    results[str(t)] = {"distinct": len(counts), "top": counts.most_common(5)}
    print(f"T={t:<4} distinct={len(counts):>2}/{args.n}  top={counts.most_common(3)}")

print("saved", log_run("temperature_sweep", vars(args), results, model=lm.name))
