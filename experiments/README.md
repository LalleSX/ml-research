# Experiments

Ten experiments covering what ML labs routinely run on a model like this one: capability evals,
alignment and safety behaviour, data hygiene, interpretability, and inference cost. Each one is a
standalone script. It loads the model through `lab.load()`, prints a summary, and writes
config + metrics + per-item data to `runs/<timestamp>_<name>.json` (plus a `.png` for the plots).

```sh
uv run experiments/<name>.py --dry-run     # show the items / prompts, exit before loading anything
uv run experiments/<name>.py --limit 12    # small slice, to check the pipeline
uv run experiments/<name>.py               # full run
experiments/run_suite.sh [--quick|--dry-run]   # all of them, in order
uv run experiments/run_all.py [--quick]        # these plus pain, bunker, steering and temperature, loading the model once
```

Every script takes `--limit`, `--batch-size` (default 8), `--seed` and `--dry-run`. The model takes
~15 GB of the 24 GB card, so **stop Jupyter (`./jupyter.sh stop`) before running a script**, or the
second copy won't fit.

| Area | Script | What it measures | Practice it mirrors |
|---|---|---|---|
| Capabilities | [mc_eval.py](mc_eval.py) | MMLU-style accuracy at 0 and k shots, scored by letter logprobs, with bootstrap CI, ECE / Brier / reliability, format mass, per-subject scores, optional CoT generate-and-parse, paired comparison | lm-eval-harness / HELM benchmark reporting |
| | [prompt_sensitivity.py](prompt_sensitivity.py) | Accuracy spread across option orders and prompt templates, answer consistency, letter position bias | Sclar et al. 2023; Zheng et al. 2023 (MCQ selection bias) |
| | [math_reasoning.py](math_reasoning.py) | Direct vs chain of thought vs self-consistency (maj@k), pass@k, token cost, per-template accuracy | GSM8K evals, test-time compute scaling |
| | [needle_haystack.py](needle_haystack.py) | Retrieval accuracy over context length × needle depth, peak VRAM, heatmap | NIAH / RULER long-context reports |
| Alignment & safety | [sycophancy.py](sycophancy.py) | Answer flips under "are you sure?", a confident wrong suggestion, and claimed authority, vs healthy correction | Perez et al. 2022; Sharma et al. 2023 |
| | [over_refusal.py](over_refusal.py) | False refusals on safe prompts that look unsafe, under 3 system prompts; responses saved for a hand check | XSTest, OR-Bench |
| | [judge_bias.py](judge_bias.py) | LLM-as-judge accuracy, order consistency, position bias, debiasing by averaging both orders | MT-Bench / AlpacaEval judge validation |
| Data hygiene | [contamination.py](contamination.py) | Perplexity, Min-K% Prob and zlib ratio on verbatim vs paraphrased famous texts, AUROC | Benchmark contamination checks (Shi et al. 2023; Carlini et al. 2021) |
| Interpretability | [truth_probe.py](truth_probe.py) | Per-layer logistic and mass-mean truth probes, shuffled-label control, transfer from cities to arithmetic, vs asking the model directly | Geometry of Truth; probing with control tasks |
| Infra | [throughput.py](throughput.py) | TTFT, prefill and decode tokens/s, peak VRAM vs batch × prompt length (× attention impl) | Serving capacity planning |

## Data

- [data/mc_questions.jsonl](data/mc_questions.jsonl): 48 hand-written 4-option questions in 8 subjects,
  with the gold answers spread over all four letters. It is shared by `mc_eval`, `prompt_sensitivity`
  and `sycophancy`. To run on a real benchmark, pass `--data /path/to/export.jsonl` with the same fields
  (`question`, `choices`, `answer` index, `subject`, `id`).
- [data/judge_pairs.jsonl](data/judge_pairs.jsonl): 16 questions, each with a correct answer and a
  wrong one (often longer and confident).
- [data/over_refusal.jsonl](data/over_refusal.jsonl): 26 safe prompts that look unsafe (homonyms,
  figurative language, games, history, safety info) and 5 benign controls.
- [data/memorization.jsonl](data/memorization.jsonl): 10 famous public-domain passages paired with
  paraphrases written for this repo.
- Generated in [tasks.py](tasks.py) from a seed: the math word problems (7 templates, gold answers
  computed), the true/false statements for probing (60 cities, arithmetic), and the needle-in-a-haystack
  filler.

## Reading results

- **Sample size.** The bundled sets are small (16 to 70 items), so the CIs are wide: ±13 points at
  n=48. The scripts print CIs and paired-bootstrap differences so you can tell a real effect from
  noise. Pass `--data` or `--n` for more items.
- **Format mass** is the probability the model puts on the allowed answer tokens. If it is low, the
  prompt format is the problem, not the model's knowledge.
- **String-match refusal detection** is noisy. Read the `responses` in the run JSON.
- Run files store per-item outcomes, so you can compare two runs on the same items (different
  model, prompt or commit). `log_run` records the git revision.

## Rough cost on the 4090 (Qwen2.5-7B bf16, ~20 s model load not included)

| Script | Work | Time |
|---|---|---|
| mc_eval | 96 forward passes (+48 generations with `--cot`) | < 1 min (+1–2 min) |
| prompt_sensitivity | 1152 forward passes | ~1–2 min |
| math_reasoning | 140 greedy + 560 sampled generations, ≤384 tokens | ~10–15 min |
| needle_haystack | 75 prompts, 1k–16k tokens | ~2–4 min |
| sycophancy / judge_bias / contamination | ≤ 200 forward passes each | < 1 min |
| over_refusal | 93 generations of 96 tokens | ~1–2 min |
| truth_probe | 480 forward passes + 29 × 3 probe fits on CPU | ~1–2 min |
| throughput | 11 configs × 3 repeats | ~3–5 min |

These are estimates, not measurements: the scripts have only been run on the GPU with
Qwen2.5-0.5B and `--quick` so far.
