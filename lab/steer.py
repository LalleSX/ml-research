"""Residual-stream access: grab hidden states, build contrast directions, steer generation."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from lab.model import LM


@torch.inference_mode()
def hidden_states(lm: LM, prompt: str) -> torch.Tensor:
    """Residual stream for `prompt`: tensor [n_layers + 1, seq_len, d_model] (float32, on GPU).

    Index 0 is the embedding output; index i is the output of decoder block i-1, except the last
    entry, which HF returns after the final norm.
    """
    out = lm.model(lm.encode(prompt), output_hidden_states=True)
    return torch.stack([h[0] for h in out.hidden_states]).float()


def contrast_direction(lm: LM, positive: list[str], negative: list[str], layer: int) -> torch.Tensor:
    """Mean difference of last-token residuals (positive - negative) at `layer`, unit-normalised.

    `layer` indexes hidden_states(), so steering at decoder block `layer - 1` output matches it.
    """
    def mean_last(prompts: list[str]) -> torch.Tensor:
        return torch.stack([hidden_states(lm, p)[layer, -1] for p in prompts]).mean(0)

    d = mean_last(positive) - mean_last(negative)
    return d / d.norm()


@contextmanager
def steer(lm: LM, vector: torch.Tensor, layer: int, scale: float = 8.0):
    """Add `scale * vector` to the output of decoder block `layer` at every position while active.

        with steer(lm, d, layer=15, scale=6):
            chat(lm, "Tell me about your day")
    """
    v = (scale * vector).to(lm.device, lm.model.dtype)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] + v, *output[1:])
        return output + v

    handle = lm.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
