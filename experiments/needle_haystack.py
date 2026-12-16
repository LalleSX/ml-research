"""Long-context retrieval: needle in a haystack over context length x needle depth.

    uv run experiments/needle_haystack.py --lengths 1000 4000 8000 16000 --depths 0 0.25 0.5 0.75 1
    uv run experiments/needle_haystack.py --lengths 32000 --depths 0.5      # near Qwen2.5's 32k native window

Why labs do it: every long-context release reports it (Kamradt's NIAH, RULER, Gemini / Claude
reports). Verifies the model can actually *use* its advertised window and finds "lost in the
middle" dips (Liu et al. 2023). Several needles (seeds) per cell; reports exact-retrieval accuracy
per cell, a heatmap, and peak VRAM per length so you know what fits next to the 15 GB of weights.
VRAM: KV cache is ~56 KB/token for Qwen2.5-7B (28 layers x 4 KV heads x 128 x 2 x bf16), so 32k ~ 1.8 GB.
"""

import argparse
import time

import torch
from tasks import NEEDLE_QUESTION, common_args, filler_sentences, needle

from lab import build_prompt, load, log_run
from lab.evals import generate_batch

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000, 8000, 16000], help="haystack size in tokens")
ap.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0], help="needle position, 0 = start")
ap.add_argument("--needles", type=int, default=3, help="different needles (seeds) per cell")
args = ap.parse_args()


def haystack(n_tokens: int, depth: float, seed: int, count_tokens) -> tuple[str, str]:
    sents, total = [], 0
    for s in filler_sentences(seed):
        sents.append(s)
        total += count_tokens(s) + 1
        if total >= n_tokens:
            break
    fact, answer = needle(seed)
    sents.insert(round(depth * len(sents)), fact)
    return " ".join(sents), answer


def prompt_text(doc: str) -> str:
    return f"Read the document below and answer the question that follows.\n\n<document>\n{doc}\n</document>\n\n{NEEDLE_QUESTION}"


if args.dry_run:
    doc, ans = haystack(300, 0.5, args.seed, lambda s: len(s.split()) * 4 // 3)
    print(f"[dry run] grid {args.lengths} x {args.depths} x {args.needles} needles = "
          f"{len(args.lengths) * len(args.depths) * args.needles} prompts. Example (~300 tokens, depth 0.5, answer {ans}):\n---")
    print(prompt_text(doc))
    raise SystemExit(0)

lm = load()


def count(s):
    return len(lm.tokenizer.encode(s, add_special_tokens=False))


cells, rows = {}, []
cuda = torch.cuda.is_available()
for n in args.lengths:
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for d in args.depths:
        hits = []
        for k in range(args.needles):
            seed = args.seed * 1000 + k
            doc, ans = haystack(n, d, seed, count)
            p = build_prompt(lm, prompt_text(doc))
            out = generate_batch(lm, [p], batch_size=1, max_new_tokens=24, temperature=0)[0]
            hit = ans.lower() in out.lower()
            hits.append(hit)
            rows.append({"length": n, "depth": d, "seed": seed, "prompt_tokens": count(p), "answer": ans, "output": out.strip(), "hit": hit})
        cells[f"{n}@{d}"] = sum(hits) / len(hits)
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    print(f"{n:>6} tokens: " + "  ".join(f"d={d:.2f}:{cells[f'{n}@{d}']:.2f}" for d in args.depths)
          + (f"   peak {peak:.1f} GiB" if peak else "") + f"   {time.time() - t0:.0f}s")
    rows.append({"length": n, "peak_gib": peak})

results = {"accuracy": cells, "rows": rows}
path = log_run("needle_haystack", vars(args), results, model=lm.name)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

grid = [[cells[f"{n}@{d}"] for n in args.lengths] for d in args.depths]
fig, ax = plt.subplots(figsize=(1.2 * len(args.lengths) + 2, 0.7 * len(args.depths) + 1.5))
im = ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(len(args.lengths)), [f"{n // 1000}k" if n >= 1000 else str(n) for n in args.lengths])
ax.set_yticks(range(len(args.depths)), [f"{d:.0%}" for d in args.depths])
ax.set(xlabel="context length (tokens)", ylabel="needle depth", title=f"Needle retrieval, {lm.name}")
for i, row in enumerate(grid):
    for j, v in enumerate(row):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
fig.tight_layout()
fig.savefig(path.with_suffix(".png"), dpi=120)
print("saved", path, "and", path.with_suffix(".png"))
