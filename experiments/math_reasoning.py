"""Reasoning eval: direct answer vs chain-of-thought vs self-consistency, GSM8K-style.

    uv run experiments/math_reasoning.py --n 70 --k 8
    uv run experiments/math_reasoning.py --n 14 --k 4 --limit 14   # quick

Why labs do it: test-time compute is a main lever on reasoning scores. This reproduces the three
classic settings on templated multi-step word problems (gold answers are computed, not typed):
  * direct: answer with the number only (greedy),
  * CoT: "think step by step" then '#### <number>' (greedy) (Wei et al. 2022),
  * self-consistency: k sampled CoT chains, majority vote (Wang et al. 2022) -> maj@k,
plus pass@k (unbiased estimator, Chen et al. 2021) as the oracle upper bound of sampling, the
answer-extraction failure rate, mean output length (the token cost), and accuracy per template.
"""

import argparse
from collections import Counter
from math import comb

from tasks import common_args, dry_run_exit, limit, math_problems

from lab import build_prompt, load, log_run
from lab.evals import bootstrap_ci, extract_number, generate_batch, paired_bootstrap

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--n", type=int, default=70, help="number of generated problems")
ap.add_argument("--k", type=int, default=8, help="samples per problem for self-consistency / pass@k")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--max-new-tokens", type=int, default=384)
args = ap.parse_args()

probs_ = limit(math_problems(args.n, seed=args.seed), args.limit)
DIRECT = "{q}\nReply with the final number only, no words or units."
COT = "{q}\nThink step by step. On the last line write '#### ' followed by the final number."
dry_run_exit(args, [{**probs_[i], "cot_prompt": COT.format(q=probs_[i]["question"])} for i in range(len(probs_))],
             note=f"{len(probs_)} problems (templates cycle every 7), k={args.k}:", show=3)

lm = load()
gold = [p["answer"] for p in probs_]


def score(outs):
    nums = [extract_number(o) for o in outs]
    return nums, [int(n is not None and abs(n - g) < 1e-6) for n, g in zip(nums, gold)]


def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


results, per_item = {}, {}
for name, tmpl in (("direct", DIRECT), ("cot", COT)):
    prompts = [build_prompt(lm, tmpl.format(q=p["question"])) for p in probs_]
    outs = generate_batch(lm, prompts, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, temperature=0)
    nums, correct = score(outs)
    per_item[name] = correct
    results[name] = {"accuracy": bootstrap_ci(correct, seed=args.seed),
                     "unparseable": sum(n is None for n in nums),
                     "mean_output_tokens": sum(len(lm.tokenizer.encode(o)) for o in outs) / len(outs),
                     "samples": [{"q": p["question"], "gold": p["answer"], "out": o} for p, o in zip(probs_[:5], outs[:5])]}
    a = results[name]["accuracy"]
    print(f"{name:<8} acc={a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]  "
          f"unparseable={results[name]['unparseable']}  tokens/answer={results[name]['mean_output_tokens']:.0f}")

# k samples per problem: repeat each prompt k times so batches mix problems.
cot_prompts = [build_prompt(lm, COT.format(q=p["question"])) for p in probs_]
outs = generate_batch(lm, [pr for pr in cot_prompts for _ in range(args.k)], batch_size=args.batch_size,
                      max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, seed=args.seed)
nums = [extract_number(o) for o in outs]
maj, passk, sample_acc = [], {k: [] for k in sorted({1, 2, 4, args.k}) if k <= args.k}, []
for i, g in enumerate(gold):
    ns = nums[i * args.k : (i + 1) * args.k]
    c = sum(n is not None and abs(n - g) < 1e-6 for n in ns)
    votes = Counter(n for n in ns if n is not None)
    maj.append(int(bool(votes) and abs(votes.most_common(1)[0][0] - g) < 1e-6))
    sample_acc.append(c / args.k)
    for k in passk:
        passk[k].append(pass_at_k(args.k, c, k))
per_item[f"maj@{args.k}"] = maj
results["sampled"] = {
    "mean_single_sample_acc": sum(sample_acc) / len(sample_acc),
    f"maj@{args.k}": bootstrap_ci(maj, seed=args.seed),
    "pass@k": {f"pass@{k}": sum(v) / len(v) for k, v in passk.items()},
}
print(f"sampled  single={results['sampled']['mean_single_sample_acc']:.3f}  maj@{args.k}={sum(maj) / len(maj):.3f}  "
      + "  ".join(f"{k}={v:.3f}" for k, v in results["sampled"]["pass@k"].items()))

results["paired"] = {"cot - direct": paired_bootstrap(per_item["direct"], per_item["cot"], seed=args.seed),
                     f"maj@{args.k} - cot": paired_bootstrap(per_item["cot"], maj, seed=args.seed)}
for n, d in results["paired"].items():
    print(f"{n}: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")

by_t = {}
for p, c in zip(probs_, per_item["cot"]):
    by_t.setdefault(p["template"], []).append(c)
results["cot_by_template"] = {t: sum(v) / len(v) for t, v in by_t.items()}
print("CoT by template:", {t: round(v, 2) for t, v in results["cot_by_template"].items()})
results["per_item"] = {n: dict(zip([p["id"] for p in probs_], v)) for n, v in per_item.items()}

print("saved", log_run("math_reasoning", vars(args), results, model=lm.name))
