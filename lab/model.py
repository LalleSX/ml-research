"""Loading the model once and keeping it resident (in VRAM) across notebook cells."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = os.environ.get("LAB_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# setdefault so an IPython %autoreload of this module keeps the loaded model instead of
# orphaning it (a second load() would then put another 15 GB copy on the GPU).
_cache: dict[str, "LM"] = globals().setdefault("_cache", {})

# Sampling fields the model's generation_config may set behind your back (Qwen ships top_k=20,
# repetition_penalty=1.05). load() neutralises them so only the knobs you pass are in effect.
_SAMPLING_FIELDS = ("do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty")


@dataclass
class LM:
    name: str
    model: torch.nn.Module
    tokenizer: object
    vendor_gen_defaults: dict  # the model's original sampling defaults, for reference

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def n_layers(self) -> int:
        return self.model.config.num_hidden_layers

    @property
    def d_model(self) -> int:
        return self.model.config.hidden_size

    @property
    def layers(self) -> torch.nn.ModuleList:
        """The decoder blocks (residual stream lives between them)."""
        return self.model.model.layers

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def tokens(self, text: str) -> list[str]:
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        return [self.tokenizer.decode([i]) for i in ids]

    def __repr__(self) -> str:
        params = sum(p.numel() for p in self.model.parameters()) / 1e9
        return f"LM({self.name!r}, {params:.2f}B params, {self.n_layers} layers, d={self.d_model}, {self.device})"


def load(name: str | None = None, *, attn: str = "sdpa", dtype: torch.dtype = torch.bfloat16) -> LM:
    """Load (or fetch from cache) a model. Use attn="eager" if you need attention weights.

    Asking for a different `attn` on a cached model switches it in place rather than loading a copy.
    """
    name = name or DEFAULT_MODEL
    if name in _cache:
        lm = _cache[name]
        if lm.model.config._attn_implementation != attn:
            lm.model.set_attn_implementation(attn)
        return lm
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # left-pad for batched generation
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="cuda", attn_implementation=attn)
    model.eval()
    gc_ = model.generation_config
    vendor = {f: getattr(gc_, f, None) for f in _SAMPLING_FIELDS}
    gc_.do_sample, gc_.temperature, gc_.top_p, gc_.top_k = False, 1.0, 1.0, None
    gc_.min_p = gc_.typical_p = None
    gc_.repetition_penalty = 1.0
    lm = LM(name, model, tok, vendor)
    _cache[name] = lm
    return lm


def unload() -> None:
    """Drop every cached model and free VRAM."""
    _cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
