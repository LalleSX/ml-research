"""Mini lab for poking at a local causal LM.

    from lab import load, chat
    lm = load()                     # Qwen/Qwen2.5-7B-Instruct by default ($LAB_MODEL overrides)
    chat(lm, "Why is the sky blue?")
"""

import os

# Keep Triton's current default explicitly; silences its "TRITON_DEFAULT_FP_FUSION is unset" warning.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from lab.generate import build_prompt, chat, complete, sample_n
from lab.model import LM, load, unload
from lab.probe import logit_lens, next_token_dist, score
from lab.runs import log_run
from lab.steer import contrast_direction, hidden_states, steer

__all__ = [
    "LM", "load", "unload",
    "build_prompt", "chat", "complete", "sample_n",
    "next_token_dist", "score", "logit_lens",
    "hidden_states", "contrast_direction", "steer",
    "log_run",
]
