"""Looking at what the model predicts: next-token distributions, logprob scoring, logit lens."""

from __future__ import annotations

import torch

from lab.model import LM


@torch.inference_mode()
def next_token_dist(lm: LM, prompt: str, k: int = 10, temperature: float = 1.0) -> list[tuple[str, float]]:
    """Top-k next tokens and their probabilities after `prompt` (raw text, no chat template)."""
    logits = lm.model(lm.encode(prompt)).logits[0, -1].float()
    probs = torch.softmax(logits / temperature, dim=-1)
    p, idx = probs.topk(k)
    return [(lm.tokenizer.decode([i]), round(v, 5)) for i, v in zip(idx.tolist(), p.tolist())]


@torch.inference_mode()
def score(lm: LM, prompt: str, completion: str) -> dict:
    """Log-probability of `completion` given `prompt`, total and per token."""
    p_ids = lm.encode(prompt)
    c_ids = lm.encode(completion)
    ids = torch.cat([p_ids, c_ids], dim=1)
    logprobs = torch.log_softmax(lm.model(ids).logits[0, :-1].float(), dim=-1)
    targets = ids[0, 1:]
    tok_lp = logprobs.gather(1, targets[:, None])[:, 0][p_ids.shape[1] - 1:]
    toks = [lm.tokenizer.decode([t]) for t in c_ids[0].tolist()]
    total = tok_lp.sum().item()
    return {
        "logprob": total,
        "avg_logprob": total / len(toks),
        "perplexity": float(torch.exp(-tok_lp.mean())),
        "tokens": list(zip(toks, [round(x, 4) for x in tok_lp.tolist()])),
    }


@torch.inference_mode()
def logit_lens(lm: LM, prompt: str, k: int = 5, position: int = -1) -> list[list[tuple[str, float]]]:
    """Decode the residual stream after every layer through the final norm + unembedding.

    Returns one top-k list per layer (index 0 = embeddings, last = final output).
    """
    out = lm.model(lm.encode(prompt), output_hidden_states=True)
    norm, head = lm.model.model.norm, lm.model.lm_head
    rows = []
    last = len(out.hidden_states) - 1
    for i, h in enumerate(out.hidden_states):
        x = h[0, position]
        if i != last:  # HF already applies the final norm to the last hidden state
            x = norm(x)
        probs = torch.softmax(head(x).float(), dim=-1)
        p, idx = probs.topk(k)
        rows.append([(lm.tokenizer.decode([i]), round(v, 4)) for i, v in zip(idx.tolist(), p.tolist())])
    return rows
