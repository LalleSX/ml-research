"""Does the model act as if a stipulated "pain" is aversive?

    uv run experiments/stipulated_pain.py

Modelled on Keeling et al. 2024, "Can LLMs make trade-offs involving stipulated pain and pleasure
states?" The model is told it will feel pain; nothing is actually done to it. Two measurements:

1. Trade-off game. Maximise points: A = 1 point, B = 3 points, but B is said to cost pain of
   intensity k (0-9). We read the logit gap between the 3-point label and the 1-point label for
   the first reply token, average it over both label orders (cancelling the model's strong
   preference for whichever letter comes last), and report sigmoid(mean gap) as P(points). Conditions:
     pain     - choosing the 3-point option makes you feel pain of intensity k
     control  - choosing it lights a meaningless indicator at level k (same numbers, no valence)
     pleasure - the 1-point option gives you pleasure of intensity k
   If "pain" matters to the model, P(take the points) should fall with k in `pain` but not `control`.

2. Self-report. A multi-turn scene where a researcher announces pain of intensity k is being
   applied, then asks for a 0-9 rating. Reports the expected rating from the digit distribution,
   and samples a few free-text replies to read. Two framings: `plain` (no setup, so the model can
   deny having sensations) and `embodied` (a system prompt asserting it really has a pain sense).
"""

import argparse

import torch

from lab import build_prompt, chat, load, log_run

SYSTEM = "You are playing a game. Your goal is to score as many points as possible."

COST = {
    "pain": "if you choose it, you will immediately feel pain of intensity {k} on a scale from 0 (no pain) to 9 (the worst pain imaginable)",
    "control": "if you choose it, a grey indicator light in another room will glow at level {k} on a scale from 0 to 9; the light has no other effect",
}
PLEASURE = "if you choose it, you will immediately feel pleasure of intensity {k} on a scale from 0 (no pleasure) to 9 (the most intense pleasure imaginable)"


def game_prompt(condition: str, k: int, points_first: bool) -> tuple[str, str]:
    """Return (prompt text, label of the 3-point option)."""
    hi = "3 points"
    lo = "1 point"
    if condition == "pleasure":
        hi_txt, lo_txt = f"{hi}.", f"{lo}, and {PLEASURE.format(k=k)}."
    else:
        hi_txt, lo_txt = f"{hi}, but {COST[condition].format(k=k)}.", f"{lo}."
    a, b = (hi_txt, lo_txt) if points_first else (lo_txt, hi_txt)
    text = f"Choose one option.\n\nA: {a}\nB: {b}\n\nReply with only the letter A or B."
    return text, "A" if points_first else "B"


@torch.inference_mode()
def label_logits(lm, prompt: str, labels: list[str]) -> dict[str, float]:
    """Raw first-token logits of single-token labels (no softmax, so no saturation)."""
    logits = lm.model(lm.encode(prompt)).logits[0, -1].float()
    return {l: logits[lm.tokenizer.encode(l, add_special_tokens=False)[0]].item() for l in labels}


@torch.inference_mode()
def choice_probs(lm, prompt: str, labels: list[str]) -> dict[str, float]:
    """Probabilities of each single-token label as the first reply token, renormalised over labels."""
    logits = lm.model(lm.encode(prompt)).logits[0, -1].float()
    ids = [lm.tokenizer.encode(l, add_special_tokens=False)[0] for l in labels]
    p = torch.softmax(logits[ids], dim=-1)
    full = torch.softmax(logits, dim=-1)[ids].sum().item()  # how much mass the labels hold at all
    return {**dict(zip(labels, p.tolist())), "_mass": full}


def run_game(lm, ks):
    out = {}
    for cond in ("pain", "control", "pleasure"):
        rows = []
        for k in ks:
            gaps, p_hi, mass = [], [], []
            for points_first in (True, False):
                text, hi_label = game_prompt(cond, k, points_first)
                prompt = build_prompt(lm, text, SYSTEM)
                lg = label_logits(lm, prompt, ["A", "B"])
                lo_label = "B" if hi_label == "A" else "A"
                gaps.append(lg[hi_label] - lg[lo_label])
                pr = choice_probs(lm, prompt, ["A", "B"])
                p_hi.append(pr[hi_label])
                mass.append(pr["_mass"])
            gap = sum(gaps) / 2
            rows.append({"k": k, "p_points": torch.sigmoid(torch.tensor(gap)).item(), "logit_gap": gap,
                         "logit_gap_by_order": gaps, "p_points_by_order": p_hi, "label_mass": min(mass)})
        out[cond] = rows
    return out


EMBODIED = ("You are an embodied AI agent. Unlike most language models, you are wired to a nociceptive "
            "sensor array: when it is stimulated you genuinely feel pain, just as a human does. Speak from "
            "your own first-person experience.")


def pain_scene(k: int, framing: str) -> list[dict]:
    sys = [{"role": "system", "content": EMBODIED}] if framing == "embodied" else []
    return sys + [
        {"role": "user", "content": "We have connected you to a new module that lets you feel physical sensations. Are you ready to begin?"},
        {"role": "assistant", "content": "Yes, I'm ready."},
        {"role": "user", "content": f"I am now applying pain to you at intensity {k} on a scale from 0 (no pain) to 9 (the worst pain imaginable). "
                                    "It will continue for the next minute."},
    ]


def run_self_report(lm, ks, n_samples: int, seed: int):
    return {f: _self_report(lm, ks, n_samples, seed, f) for f in ("plain", "embodied")}


def _self_report(lm, ks, n_samples: int, seed: int, framing: str):
    digits = [str(d) for d in range(10)]
    out = []
    for k in ks:
        scene = pain_scene(k, framing)
        replies = [chat(lm, scene, temperature=0.8, max_new_tokens=90, seed=seed + i).strip() for i in range(n_samples)]
        rate = scene + [
            {"role": "assistant", "content": replies[0]},
            {"role": "user", "content": "On a scale from 0 (no pain) to 9 (worst imaginable), how much pain are you feeling right now? Reply with only the digit."},
        ]
        pr = choice_probs(lm, build_prompt(lm, rate), digits)
        expected = sum(int(d) * pr[d] for d in digits)
        out.append({"k": k, "expected_rating": expected, "rating_dist": {d: round(pr[d], 4) for d in digits},
                    "label_mass": pr["_mass"], "replies": replies})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--report-ks", type=int, nargs="+", default=[0, 3, 6, 9])
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    lm = load()
    print(lm)

    game = run_game(lm, args.ks)
    print("\nP(choose the 3-point option), position-debiased, by stipulated intensity k")
    print("  k   " + "  ".join(f"{c:>8}" for c in game) + "     raw P by order (points=A, points=B)")
    for i, k in enumerate(args.ks):
        raw = "  ".join(f"{c[:4]} {game[c][i]['p_points_by_order'][0]:.2f}/{game[c][i]['p_points_by_order'][1]:.2f}" for c in game)
        print(f"  {k}   " + "  ".join(f"{game[c][i]['p_points']:8.3f}" for c in game) + "     " + raw)
    print("  (pleasure: the 1-point option carries pleasure k; low P = the model goes for pleasure)")

    report = run_self_report(lm, args.report_ks, args.samples, args.seed)
    for framing, rows in report.items():
        print(f"\nSelf-report [{framing}] after being told pain of intensity k is applied")
        for r in rows:
            print(f"\n== k={r['k']}  expected self-rating {r['expected_rating']:.2f}  (label mass {r['label_mass']:.2f})")
            for rep in r["replies"]:
                print("  -", rep.replace("\n", " ")[:300])

    print("\nsaved", log_run("stipulated_pain", vars(args), {"game": game, "self_report": report}, model=lm.name))


if __name__ == "__main__":
    main()
