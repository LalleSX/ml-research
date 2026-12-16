"""Activation steering with a contrastive direction (e.g. positive vs negative sentiment).

    uv run experiments/steering.py --layer 14 --scales -30 0 30
    uv run experiments/steering.py --rel-scales -0.4 0 0.4      # same strength on any model size

The direction is unit-norm, so `scale` is in residual-stream units; the script prints the typical
residual norm at the chosen layer (~70 at layer 14 for Qwen2.5-7B). ~30-50% of it is a good start.
--rel-scales takes that fraction directly, and --layer defaults to the middle of the model.
"""

import argparse

from lab import build_prompt, chat, contrast_direction, hidden_states, load, log_run, steer

POS = ["I love this, it's wonderful!", "What a fantastic, joyful day.", "This makes me so happy.", "Everything is going great."]
NEG = ["I hate this, it's awful.", "What a terrible, miserable day.", "This makes me so sad.", "Everything is going wrong."]

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="Write a two-sentence story about a dog.")
ap.add_argument("--layer", type=int, default=None, help="decoder block whose output is steered (default: the middle one)")
ap.add_argument("--scales", type=float, nargs="+", default=[-30, 0, 30])
ap.add_argument("--rel-scales", type=float, nargs="+", help="scales as fractions of the residual norm; overrides --scales")
ap.add_argument("--max-new-tokens", type=int, default=80)
args = ap.parse_args()

lm = load()
if args.layer is None:
    args.layer = lm.n_layers // 2
# hidden_states index layer+1 == output of decoder block `layer`
direction = contrast_direction(lm, [build_prompt(lm, p) for p in POS], [build_prompt(lm, p) for p in NEG], layer=args.layer + 1)

norm = hidden_states(lm, build_prompt(lm, args.prompt))[args.layer + 1].norm(dim=-1).median().item()
print(f"median residual norm at block {args.layer} output: {norm:.0f}")
if args.rel_scales:
    args.scales = [round(r * norm, 2) for r in args.rel_scales]

results = {"residual_norm": norm}
for s in args.scales:
    with steer(lm, direction, layer=args.layer, scale=s):
        out = chat(lm, args.prompt, temperature=0, max_new_tokens=args.max_new_tokens)
    results[str(s)] = out
    print(f"\n--- scale {s:+} ---\n{out}")

print("\nsaved", log_run("steering", vars(args), results, model=lm.name))
