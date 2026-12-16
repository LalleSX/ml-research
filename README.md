# ml-research: a mini LLM lab

A small lab for experiments on a local 7B model (default: **Qwen/Qwen2.5-7B-Instruct**, bf16, ~15 GB VRAM)
running on the RTX 4090 via 🤗 Transformers + PyTorch, with full access to logits and the residual stream.

## Setup

```sh
uv sync                                                    # Python 3.13 venv in .venv/
uvx --from 'huggingface_hub[hf_xet]' hf download Qwen/Qwen2.5-7B-Instruct   # already done; lands in $HF_HUB_CACHE (~/aimodels/hub)
```

Use another model with `LAB_MODEL=org/name` (any HF causal LM with a Llama/Qwen-style `model.model.layers`).

## Ways in

| What | How |
|---|---|
| Terminal chat with knobs (`/temp`, `/system`, `/show`, …) | `uv run lab-chat` |
| Notebook playground | `./jupyter.sh open`, then `notebooks/quickstart.ipynb` |
| Scripted experiments | `uv run experiments/temperature_sweep.py`, `uv run experiments/steering.py` |
| Lab-style eval suite (benchmarks, sycophancy, over-refusal, probes, long context, throughput…) | [experiments/README.md](experiments/README.md), `experiments/run_suite.sh` |
| Everything with one model load, e.g. to compare models | `uv run experiments/run_all.py` |
| Bigger models on a Google Colab GPU | [colab/README.md](colab/README.md), `colab/run.sh` |

## Jupyter

`./jupyter.sh` starts JupyterLab detached on `127.0.0.1:8888` (or reuses the one already running)
and prints its URL; `./jupyter.sh open` also opens the browser, `stop` shuts it down and frees the
model's VRAM, `log` follows `$XDG_STATE_HOME/ml-research/jupyter.log`. Or run it in the
foreground: `uv run jupyter lab`.

Use the **ml-research (Qwen lab)** kernel (registered in `~/.local/share/jupyter/kernels/`, so
VS Code or any other Jupyter frontend can pick it too). It has `%autoreload 2` on: edits to
`lab/*.py` apply to the running kernel on the next cell, without reloading the model. Re-register
after recreating `.venv`:

```sh
uv run python -m ipykernel install --user --name ml-research --display-name "ml-research (Qwen lab)"
# then re-add the two --InteractiveShellApp autoreload args to the kernel.json argv
```

One kernel holds the model (~15 GB). A second notebook with its own kernel loads a second copy and
won't fit next to the first: shut down kernels you're done with (Running Terminals and Kernels tab).

## The `lab` API

```python
from lab import *
lm = load()                                   # cached: calling again is free; unload() frees VRAM

chat(lm, "Explain RoPE", system="Be terse", temperature=0.7, seed=1, stream=True)
complete(lm, "The capital of France is", temperature=0)     # raw text, no chat template
sample_n(lm, "Pick a number 1-10", n=20, temperature=1.0)   # batched samples
build_prompt(lm, "hi")                        # exact chat-template string the model sees

next_token_dist(lm, "The capital of France is", k=10)        # [(token, prob), ...]
score(lm, "Q: 2+2?\nA:", " 4")                # logprob / perplexity of a completion, per token
logit_lens(lm, "The Eiffel Tower is in the city of")         # top tokens decoded at every layer

hidden_states(lm, prompt)                     # [n_layers+1, seq, d_model] residual stream
d = contrast_direction(lm, pos_prompts, neg_prompts, layer=15)
with steer(lm, d, layer=14, scale=8):         # add a vector to block 14's output
    chat(lm, "How are you?")

log_run("my_experiment", config, results, model=lm.name)    # -> runs/<timestamp>_my_experiment.json
```

Sampling is explicit: `load()` neutralises the model's shipped generation defaults (Qwen hides
`top_k=20, repetition_penalty=1.05` in its config), so only what you pass applies. Extra
`generate()` kwargs (e.g. `repetition_penalty=1.1`, `min_p=0.05`) pass straight through; the
originals are in `lm.vendor_gen_defaults`.

Need attention weights? `load(attn="eager")` and pass `output_attentions=True` to `lm.model(...)`.

## Layout

```
lab/            library (model loading, generation, probes, steering, eval helpers, run logging)
experiments/    runnable experiment scripts, each logs to runs/ (datasets in experiments/data/)
notebooks/      interactive exploration
colab/          run the experiments on a rented Colab GPU
runs/           experiment outputs (git-ignored)
```
