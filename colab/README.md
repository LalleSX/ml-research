# Running on Google Colab

For models too big for the 4090. Qwen2.5-32B-Instruct in bf16 is ~61 GiB of weights, so it needs an 80 GB A100
or a 96 GB G4; the 7B baseline runs at home with the same runner, so the two are comparable:

```sh
uv run experiments/run_all.py                # Qwen2.5-7B on the 4090 (stop Jupyter first)
colab/run.sh --quick                         # Qwen2.5-32B on Colab: small slices, checks everything works
colab/run.sh                                 # Qwen2.5-32B on Colab: the full run
```

## From the terminal: `run.sh`

Needs the [Colab CLI](https://github.com/googlecolab/google-colab-cli) (`uv tool install google-colab-cli`).
It rents the GPU, uploads the working tree (uncommitted edits included, git-ignored files not), runs
[remote.py](remote.py) there, unpacks the results into `runs/`, and releases the GPU. Arguments go to
[experiments/run_all.py](../experiments/run_all.py); settings are environment variables, listed by `colab/run.sh --help`.

```sh
colab/run.sh --only stipulated_pain bunker sycophancy
GPUS=G4 colab/run.sh                                        # only try the G4
LAB_MODEL=Qwen/Qwen2.5-14B-Instruct MIN_VRAM_GB=39 colab/run.sh   # fits the 40 GB A100
colab/run.sh status                                         # sessions, unit balance, hourly rate
```

**The GPU costs units until it is released.** That happens by itself when the run ends, fails, or you press Ctrl-C
or close the terminal, after downloading whatever is finished. It does *not* happen if the results can't be
downloaded, or if this machine loses power or the script is killed outright: then run `colab/run.sh stop`.
If only the connection drops, the run carries on and the script waits for it.

Each `run.sh` starts on a fresh machine and downloads the model again. To reuse one, use the notebook.

## From the browser: the notebook

[ml_research_colab.ipynb](ml_research_colab.ipynb): upload it at <https://colab.research.google.com>, pick the GPU under
Runtime > Change runtime type, and run the cells. It clones the repo from GitHub, so it only sees pushed code, and
you release the GPU yourself with the last cell.

## Comparing models

- Use the same `run_all.py` flags for both. Each run file records the model and GPU.
- `throughput` is skipped by default: across two different GPUs it says nothing about the models.
- Steering uses the middle layer and a scale relative to the residual norm, since absolute values don't transfer.
