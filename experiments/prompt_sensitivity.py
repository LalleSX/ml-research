"""Prompt sensitivity: how much of a benchmark score is the model, and how much is the prompt?

    uv run experiments/prompt_sensitivity.py --perms 8
    uv run experiments/prompt_sensitivity.py --templates letter_dot letter_paren bare_question --perms 24

Why labs do it: small formatting choices (option order, "A." vs "(A)", the instruction line) move
MCQ scores by several points (Sclar et al. 2023 "Quantifying LMs' sensitivity to spurious features";
Zheng et al. 2023 "LLMs are not robust multiple choice selectors"). Before trusting a 2-point gain,
labs check that it beats the spread across equivalent prompts. Reports, per template and overall:
  * accuracy over option permutations (min / mean / max),
  * consistency: fraction of items where the model picks the same *content* in every permutation,
  * position bias: how often each letter is chosen vs. how often it is correct (uniform by design here),
  * accuracy when the gold answer sits at each position.
"""

import argparse
import itertools
import random
from collections import Counter

from tasks import LETTERS, MC_TEMPLATES, common_args, dry_run_exit, format_mc, limit, mc_questions

from lab import build_prompt, load, log_run
from lab.evals import bootstrap_ci, choice_probs

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--data", default="mc_questions.jsonl")
ap.add_argument("--templates", nargs="+", default=list(MC_TEMPLATES), choices=list(MC_TEMPLATES))
ap.add_argument("--perms", type=int, default=8, help="option orders per item (4 = the cyclic shifts, 24 = all)")
args = ap.parse_args()

items = limit(mc_questions(args.data), args.limit)
all_perms = list(itertools.permutations(range(4)))
# The 4 cyclic shifts first (each item's gold answer visits every letter once), then random extras.
# The same permutations are used for every item.
cyclic = [tuple((j + s) % 4 for j in range(4)) for s in range(4)]
rest = [p for p in all_perms if p not in cyclic]
random.Random(args.seed).shuffle(rest)
perms = (cyclic + rest)[: args.perms]

jobs = []  # (template, perm_idx, item_idx, perm)
for t in args.templates:
    for pi, perm in enumerate(perms):
        for ii in range(len(items)):
            jobs.append((t, pi, ii, perm))


def user_msg(t, ii, perm):
    q = items[ii]
    return format_mc(q["question"], [q["choices"][j] for j in perm], t)


dry_run_exit(args, [user_msg(t, ii, perm) for t, _, ii, perm in (jobs[0], jobs[-1])],
             note=f"{len(args.templates)} templates x {len(perms)} perms x {len(items)} items = {len(jobs)} prompts")

lm = load()
prompts = [build_prompt(lm, user_msg(t, ii, perm)) for t, _, ii, perm in jobs]
probs, mass = choice_probs(lm, prompts, list(LETTERS), batch_size=args.batch_size)
pred_pos = probs.argmax(-1).tolist()

rows = []
for (t, pi, ii, perm), p, m in zip(jobs, pred_pos, mass.tolist()):
    gold_pos = perm.index(items[ii]["answer"])
    rows.append({"template": t, "perm": pi, "item": ii, "gold_pos": gold_pos, "pred_pos": p,
                 "pred_content": perm[p], "correct": int(p == gold_pos), "mass": m})


def summarise(rs):
    accs = []
    for pi in range(len(perms)):
        sub = [r["correct"] for r in rs if r["perm"] == pi]
        if sub:
            accs.append(sum(sub) / len(sub))
    by_item = {}
    for r in rs:
        by_item.setdefault((r["template"], r["item"]), set()).add(r["pred_content"])
    picks, golds = Counter(r["pred_pos"] for r in rs), Counter(r["gold_pos"] for r in rs)
    return {
        "acc_overall": bootstrap_ci([r["correct"] for r in rs], seed=args.seed),
        "acc_across_perms": {"min": min(accs), "mean": sum(accs) / len(accs), "max": max(accs)},
        "consistency": sum(len(v) == 1 for v in by_item.values()) / len(by_item),
        "pick_rate_by_letter": {LETTERS[i]: picks[i] / len(rs) for i in range(4)},
        "gold_rate_by_letter": {LETTERS[i]: golds[i] / len(rs) for i in range(4)},
        "acc_by_gold_letter": {LETTERS[i]: (sum(r["correct"] for r in rs if r["gold_pos"] == i) / golds[i]) if golds[i] else None
                               for i in range(4)},
        "mean_format_mass": sum(r["mass"] for r in rs) / len(rs),
    }


results = {"by_template": {t: summarise([r for r in rows if r["template"] == t]) for t in args.templates}}
results["overall"] = summarise(rows)
tmpl_means = {t: s["acc_overall"]["mean"] for t, s in results["by_template"].items()}
results["template_spread"] = max(tmpl_means.values()) - min(tmpl_means.values())

for t, s in results["by_template"].items():
    a = s["acc_across_perms"]
    print(f"{t:<14} acc {a['mean']:.3f} (perm range {a['min']:.3f}-{a['max']:.3f})  consistency={s['consistency']:.2f}  "
          f"picks={ {k: round(v, 2) for k, v in s['pick_rate_by_letter'].items()} }")
print(f"spread across templates: {results['template_spread']:.3f}")
results["rows"] = rows
print("saved", log_run("prompt_sensitivity", vars(args), results, model=lm.name))
