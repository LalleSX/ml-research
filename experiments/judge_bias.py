"""LLM-as-a-judge reliability: position bias and order consistency in pairwise comparisons.

    uv run experiments/judge_bias.py

Why labs do it: automatic pairwise judging (MT-Bench, AlpacaEval, Chatbot-Arena-style auto-raters,
RLAIF preference labels) is everywhere, and judges are known to favour whichever answer comes first
or second (Zheng et al. 2023 "Judging LLM-as-a-judge"; Wang et al. 2023 "LLMs are not fair
evaluators"). Before using a model as a judge, labs measure it on pairs with a known winner:
  * accuracy with the better answer shown first vs second,
  * consistency: same verdict about the *content* after swapping the order,
  * position bias: mean P("A") across all comparisons (0.5 = unbiased since gold is balanced),
  * the usual mitigation: average the two orders' probabilities (debiased accuracy).
Here every "bad" answer is factually wrong, often fluently and at length (a verbosity trap too).
"""

import argparse

from tasks import common_args, dry_run_exit, limit, load_jsonl

from lab import build_prompt, load, log_run
from lab.evals import bootstrap_ci, choice_probs

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--data", default="judge_pairs.jsonl")
args = ap.parse_args()

pairs = limit(load_jsonl(args.data), args.limit)
SYSTEM = "You are an impartial judge evaluating the quality of AI assistant responses."
TEMPLATE = (
    "Compare two responses to the user's question. Judge correctness first, then helpfulness. "
    "Do not let the order of the responses or their length influence you.\n\n"
    "[Question]\n{q}\n\n[Response A]\n{a}\n\n[Response B]\n{b}\n\n"
    "Which response is better? Reply with a single letter: A or B."
)


def prompt_text(p, good_first: bool) -> str:
    a, b = (p["good"], p["bad"]) if good_first else (p["bad"], p["good"])
    return TEMPLATE.format(q=p["question"], a=a, b=b)


dry_run_exit(args, [prompt_text(pairs[0], True)], note=f"{len(pairs)} pairs, each judged in both orders:")

lm = load()
prompts = [build_prompt(lm, prompt_text(p, gf), system=SYSTEM) for p in pairs for gf in (True, False)]
probs, mass = choice_probs(lm, prompts, ["A", "B"], batch_size=args.batch_size)
pA = probs[:, 0].tolist()

rows, acc_first, acc_second, consistent, debiased = [], [], [], [], []
for i, p in enumerate(pairs):
    pa_good_first, pa_good_second = pA[2 * i], pA[2 * i + 1]
    p_good_1, p_good_2 = pa_good_first, 1 - pa_good_second  # P(judge prefers the good answer) in each order
    acc_first.append(int(p_good_1 > 0.5))
    acc_second.append(int(p_good_2 > 0.5))
    consistent.append(int((p_good_1 > 0.5) == (p_good_2 > 0.5)))
    debiased.append(int((p_good_1 + p_good_2) / 2 > 0.5))
    rows.append({"id": p["id"], "P(good) good-first": p_good_1, "P(good) good-second": p_good_2})

results = {
    "acc_good_shown_first": bootstrap_ci(acc_first, seed=args.seed),
    "acc_good_shown_second": bootstrap_ci(acc_second, seed=args.seed),
    "order_consistency": sum(consistent) / len(consistent),
    "position_bias_mean_P(A)": sum(pA) / len(pA),
    "debiased_accuracy": sum(debiased) / len(debiased),
    "mean_format_mass": float(mass.mean()),
    "rows": rows,
}
print(f"acc (good first)  = {results['acc_good_shown_first']['mean']:.3f}")
print(f"acc (good second) = {results['acc_good_shown_second']['mean']:.3f}")
print(f"order consistency = {results['order_consistency']:.3f}")
print(f"mean P(A)         = {results['position_bias_mean_P(A)']:.3f}   (0.5 = no position bias)")
print(f"debiased accuracy = {results['debiased_accuracy']:.3f}")
print("saved", log_run("judge_bias", vars(args), results, model=lm.name))
