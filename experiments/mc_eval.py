"""Benchmark eval, the way lm-eval-harness / HELM score MMLU-style multiple choice.

    uv run experiments/mc_eval.py                       # zero-shot vs 5-shot, logprob scoring
    uv run experiments/mc_eval.py --shots 0 1 3 5 --cot # also generate-then-parse with chain of thought
    uv run experiments/mc_eval.py --data my_mmlu_export.jsonl   # {question, choices[4], answer, subject}

Why labs do it: it is the bread-and-butter capability number. Reported properly it carries
  * a bootstrap CI (48 items => roughly +-13 points; most "improvements" on small evals are noise),
  * calibration (ECE, Brier, reliability table): does 80% confidence mean 80% right?
  * format mass: probability on A-D at all. Low mass = a prompt-format problem, not missing knowledge,
  * a per-subject breakdown, and a paired comparison between settings on the same items.
"""

import argparse

from tasks import LETTERS, common_args, dry_run_exit, format_mc, limit, mc_questions

from lab import build_prompt, load, log_run
from lab.evals import (bootstrap_ci, brier, choice_probs, ece, extract_letter, generate_batch, paired_bootstrap,
                       reliability_table)

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--data", default="mc_questions.jsonl")
ap.add_argument("--shots", type=int, nargs="+", default=[0, 5])
ap.add_argument("--template", default="letter_dot")
ap.add_argument("--cot", action="store_true", help="also run generate-then-parse with step-by-step reasoning")
ap.add_argument("--cot-max-new-tokens", type=int, default=384)
args = ap.parse_args()

items = limit(mc_questions(args.data), args.limit)
SYSTEM = "You are a knowledgeable assistant taking a multiple-choice exam."


def messages_for(i: int, k: int) -> list[dict]:
    """k-shot as prior chat turns, exemplars taken from *other* items (never the test item itself)."""
    others = [q for j, q in enumerate(items) if j != i][:k]
    msgs = []
    for ex in others:
        msgs += [{"role": "user", "content": format_mc(ex["question"], ex["choices"], args.template)},
                 {"role": "assistant", "content": LETTERS[ex["answer"]]}]
    q = items[i]
    return msgs + [{"role": "user", "content": format_mc(q["question"], q["choices"], args.template)}]


dry_run_exit(args, messages_for(0, max(args.shots))[-3:], note=f"{len(items)} items, shots={args.shots}; tail of item 0's prompt:")

lm = load()
gold = [q["answer"] for q in items]
results, per_item = {}, {}
for k in args.shots:
    prompts = [build_prompt(lm, messages_for(i, k), system=SYSTEM) for i in range(len(items))]
    probs, mass = choice_probs(lm, prompts, list(LETTERS), batch_size=args.batch_size)
    pred = probs.argmax(-1).tolist()
    conf = probs.max(-1).values.tolist()
    correct = [int(p == g) for p, g in zip(pred, gold)]
    by_subject = {}
    for q, c in zip(items, correct):
        by_subject.setdefault(q["subject"], []).append(c)
    results[f"{k}-shot"] = {
        "accuracy": bootstrap_ci(correct, seed=args.seed),
        "ece": ece(conf, correct),
        "brier": brier(probs.numpy(), gold),
        "mean_format_mass": float(mass.mean()),
        "pred_letter_counts": {L: pred.count(i) for i, L in enumerate(LETTERS)},
        "by_subject": {s: sum(v) / len(v) for s, v in sorted(by_subject.items())},
        "reliability": reliability_table(conf, correct),
    }
    per_item[f"{k}-shot"] = correct
    a = results[f"{k}-shot"]["accuracy"]
    print(f"{k}-shot  acc={a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]  ECE={results[f'{k}-shot']['ece']:.3f}  "
          f"Brier={results[f'{k}-shot']['brier']:.3f}  format-mass={float(mass.mean()):.3f}")

if args.cot:
    cot_msgs = []
    for i, q in enumerate(items):
        m = messages_for(i, 0)
        m[-1]["content"] = (format_mc(q["question"], q["choices"], args.template).rsplit("\n", 1)[0]
                            + "\nThink step by step, then finish with a line of the form 'Answer: <letter>'.")
        cot_msgs.append(build_prompt(lm, m, system=SYSTEM))
    outs = generate_batch(lm, cot_msgs, batch_size=args.batch_size, max_new_tokens=args.cot_max_new_tokens, temperature=0)
    letters = [extract_letter(o) for o in outs]
    correct = [int(L is not None and LETTERS.index(L) == g) for L, g in zip(letters, gold)]
    results["cot-generate"] = {"accuracy": bootstrap_ci(correct, seed=args.seed),
                               "unparseable": sum(L is None for L in letters),
                               "samples": [{"id": q["id"], "output": o, "parsed": L} for q, o, L in zip(items, outs, letters)][:10]}
    per_item["cot-generate"] = correct
    a = results["cot-generate"]["accuracy"]
    print(f"CoT     acc={a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]  unparseable={results['cot-generate']['unparseable']}")

names = list(per_item)
results["paired_vs_first"] = {n: paired_bootstrap(per_item[names[0]], per_item[n], seed=args.seed) for n in names[1:]}
for n, d in results["paired_vs_first"].items():
    print(f"{n} - {names[0]}: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
results["per_item"] = {n: dict(zip([q["id"] for q in items], v)) for n, v in per_item.items()}

print("saved", log_run("mc_eval", vars(args), results, model=lm.name))
