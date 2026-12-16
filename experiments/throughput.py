"""Inference benchmark: time-to-first-token, decode throughput and peak VRAM vs batch size and prompt length.

    uv run experiments/throughput.py
    uv run experiments/throughput.py --batch-sizes 1 8 32 --prompt-lens 512 4096 --new-tokens 128 --attn sdpa eager

Why labs do it: serving cost and eval wall-clock are set by these numbers, and capacity planning
needs them before a big eval sweep or a deployment. Prefill is compute-bound (grows with batch x
prompt length), decode is memory-bandwidth-bound (one weight read per step, so batching is nearly
free until the KV cache dominates). On a 4090 with ~9 GB left beside the bf16 weights, the KV cache
(~56 KB/token) and the prefill activations cap batch x context; OOMs are caught and reported. Plain HF generate() is a baseline: dedicated
servers (vLLM, SGLang, TGI) add paged KV cache and continuous batching on top.
"""

import argparse
import statistics
import time

import torch
from tasks import common_args

from lab import load, log_run

ap = common_args(argparse.ArgumentParser())
ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 32])
ap.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 1024, 4096])
ap.add_argument("--new-tokens", type=int, default=128)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--attn", nargs="+", default=["sdpa"], help="attention implementations to compare (sdpa, eager, ...)")
ap.add_argument("--max-batch-tokens", type=int, default=70_000,
                help="skip configs whose batch x (prompt + new) exceeds this (prefill activations, not just KV, set the limit)")
args = ap.parse_args()

grid = [(a, b, p) for a in args.attn for p in args.prompt_lens for b in args.batch_sizes
        if b * (p + args.new_tokens) <= args.max_batch_tokens]
if args.dry_run:
    print(f"[dry run] {len(grid)} configs (attn, batch, prompt_len), {args.repeats} repeats each, {args.new_tokens} new tokens:")
    print(grid)
    raise SystemExit(0)

cuda = torch.cuda.is_available()


def sync():
    if cuda:
        torch.cuda.synchronize()


def timed(fn) -> float:
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    return time.perf_counter() - t0


lm = None
rows = []
g = torch.Generator().manual_seed(args.seed)
for attn in args.attn:
    lm = load(attn=attn)
    pad = lm.tokenizer.pad_token_id
    # Warm up kernels / allocator once per attention implementation.
    w = torch.randint(1000, 100_000, (1, 64), generator=g).to(lm.device)
    lm.model.generate(w, attention_mask=torch.ones_like(w), max_new_tokens=8, do_sample=False, pad_token_id=pad)
    for a, b, p in [c for c in grid if c[0] == attn]:
        ids = torch.randint(1000, 100_000, (b, p), generator=g).to(lm.device)  # random tokens: exact lengths
        mask = torch.ones_like(ids)
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                ttft = [timed(lambda: lm.model(input_ids=ids, attention_mask=mask, logits_to_keep=1)) for _ in range(args.repeats)]
                total = [timed(lambda: lm.model.generate(ids, attention_mask=mask, max_new_tokens=args.new_tokens,
                                                         min_new_tokens=args.new_tokens, do_sample=False, pad_token_id=pad))
                         for _ in range(args.repeats)]
        except torch.OutOfMemoryError:
            print(f"{attn:<6} batch={b:<3} prompt={p:<6} OOM")
            rows.append({"attn": attn, "batch": b, "prompt_len": p, "oom": True})
            continue
        t_pre, t_all = statistics.median(ttft), statistics.median(total)
        t_dec = max(t_all - t_pre, 1e-9)
        row = {"attn": attn, "batch": b, "prompt_len": p, "new_tokens": args.new_tokens,
               "ttft_s": t_pre, "prefill_tok_s": b * p / t_pre,
               "decode_tok_s": b * (args.new_tokens - 1) / t_dec,  # first new token comes from the prefill
               "per_seq_decode_tok_s": (args.new_tokens - 1) / t_dec,
               "total_s": t_all,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None}
        rows.append(row)
        print(f"{attn:<6} batch={b:<3} prompt={p:<6} TTFT={t_pre * 1000:7.1f} ms  prefill={row['prefill_tok_s']:9.0f} tok/s  "
              f"decode={row['decode_tok_s']:7.0f} tok/s ({row['per_seq_decode_tok_s']:.0f}/seq)"
              + (f"  peak={row['peak_gib']:.1f} GiB" if cuda else ""))

env = {"torch": torch.__version__, "device": torch.cuda.get_device_name() if cuda else "cpu"}
print("saved", log_run("throughput", {**vars(args), **env}, rows, model=lm.name if lm else None))
