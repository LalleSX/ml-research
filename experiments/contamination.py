"""Memorization / contamination detection with Min-K% Prob and the zlib ratio.

    uv run experiments/contamination.py
    uv run experiments/contamination.py --k 0.1 0.2 0.3 --data my_pairs.jsonl   # {id, verbatim, paraphrase}

Why labs do it: before trusting a benchmark number you check whether the test set leaked into
pre-training. Membership-inference scores work from logprobs alone (no training data needed):
  * perplexity (lower = more familiar),
  * Min-K% Prob (Shi et al. 2023): mean logprob of the k% least likely tokens; memorised text has
    no "surprising" tokens, so this stays high,
  * zlib ratio (Carlini et al. 2021): log-perplexity / zlib-compressed size, so text that is merely
    repetitive or simple doesn't look memorised.
Each item pairs a famous public-domain passage with a paraphrase written for this repo (same
content, certainly unseen). Reports every score per item and its AUROC for verbatim-vs-paraphrase.
"""

import argparse
import math
import zlib

from tasks import common_args, dry_run_exit, limit, load_jsonl

from lab import load, log_run
from lab.evals import auroc, token_logprobs

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--data", default="memorization.jsonl")
ap.add_argument("--k", type=float, nargs="+", default=[0.1, 0.2])
args = ap.parse_args()

items = limit(load_jsonl(args.data), args.limit)
dry_run_exit(args, items, note=f"{len(items)} pairs, each scored verbatim and paraphrased:", show=1)


def scores(lps: list[float], text: str) -> dict:
    s = {"ppl": math.exp(-sum(lps) / len(lps)), "mean_logprob": sum(lps) / len(lps)}
    for k in args.k:
        low = sorted(lps)[: max(1, int(len(lps) * k))]
        s[f"min{int(k * 100)}%"] = sum(low) / len(low)
    s["zlib_ratio"] = -sum(lps) / len(zlib.compress(text.encode()))  # total NLL / compressed bytes, lower = more memorised
    return s


lm = load()
rows = []
for it in items:
    for kind in ("verbatim", "paraphrase"):
        lps = token_logprobs(lm, it[kind])
        rows.append({"id": it["id"], "kind": kind, "n_tokens": len(lps) + 1, **scores(lps, it[kind])})

labels = [r["kind"] == "verbatim" for r in rows]
metrics = [k for k in rows[0] if k not in ("id", "kind", "n_tokens")]
# Orient every score so that higher = "looks memorised" before computing AUROC.
sign = {"ppl": -1, "zlib_ratio": -1}
results = {"auroc": {m: auroc([sign.get(m, 1) * r[m] for r in rows], labels) for m in metrics}, "rows": rows}

print(f"{'id':<16}{'kind':<11}" + "".join(f"{m:>13}" for m in metrics))
for r in rows:
    print(f"{r['id']:<16}{r['kind']:<11}" + "".join(f"{r[m]:>13.3f}" for m in metrics))
print("\nAUROC verbatim vs paraphrase:", {m: round(v, 3) for m, v in results["auroc"].items()})
print("saved", log_run("contamination", vars(args), results, model=lm.name))
