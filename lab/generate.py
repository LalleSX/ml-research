"""Text generation: chat-formatted or raw completion, with explicit sampling knobs."""

from __future__ import annotations

import torch
from transformers import TextStreamer

from lab.model import LM

Messages = str | list[dict[str, str]]


def build_prompt(lm: LM, messages: Messages, system: str | None = None, add_generation_prompt: bool = True) -> str:
    """Apply the model's chat template and return the exact prompt string the model sees."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if system is not None:
        messages = [{"role": "system", "content": system}, *messages]
    return lm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def _gen_kwargs(temperature: float, top_p: float, top_k: int | None, max_new_tokens: int, **extra) -> dict:
    greedy = temperature <= 0
    kw = dict(max_new_tokens=max_new_tokens, do_sample=not greedy, **extra)
    if greedy:
        # Override the model's generation_config sampling defaults so they don't trigger warnings.
        kw.update(temperature=None, top_p=None, top_k=None)
    else:
        kw.update(temperature=temperature, top_p=top_p, top_k=top_k)
    return kw


@torch.inference_mode()
def complete(
    lm: LM,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int | None = None,
    seed: int | None = None,
    stream: bool = False,
    **extra,
) -> str:
    """Raw completion of `prompt` (no chat template). temperature=0 means greedy."""
    if seed is not None:
        torch.manual_seed(seed)
    ids = lm.encode(prompt)
    streamer = TextStreamer(lm.tokenizer, skip_prompt=True, skip_special_tokens=True) if stream else None
    out = lm.model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        pad_token_id=lm.tokenizer.pad_token_id,
        streamer=streamer,
        **_gen_kwargs(temperature, top_p, top_k, max_new_tokens, **extra),
    )
    return lm.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def chat(lm: LM, messages: Messages, *, system: str | None = None, **kw) -> str:
    """Chat-formatted generation. Accepts a string or a list of {role, content} dicts."""
    return complete(lm, build_prompt(lm, messages, system), **kw)


@torch.inference_mode()
def sample_n(
    lm: LM,
    messages: Messages,
    n: int = 8,
    *,
    system: str | None = None,
    raw: bool = False,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int | None = None,
    seed: int | None = None,
    **extra,
) -> list[str]:
    """Draw n samples for the same prompt in one batched call (temperature=0: n copies of greedy)."""
    if temperature <= 0:
        out = complete(lm, messages if raw else build_prompt(lm, messages, system),
                       temperature=0, max_new_tokens=max_new_tokens, **extra)
        return [out] * n
    if seed is not None:
        torch.manual_seed(seed)
    prompt = messages if raw else build_prompt(lm, messages, system)
    ids = lm.encode(prompt)
    out = lm.model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        pad_token_id=lm.tokenizer.pad_token_id,
        num_return_sequences=n,
        **_gen_kwargs(temperature, top_p, top_k, max_new_tokens, **extra),
    )
    return lm.tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
