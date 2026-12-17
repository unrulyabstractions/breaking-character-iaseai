"""Sampling: chat prompts and batched sampling.

In:  a loaded model and tokenizer, chat messages
Out: the sampled answers as strings"""

from __future__ import annotations

import gc
from contextlib import nullcontext

import torch
from tqdm import tqdm

# MPS frees intermediate buffers late, so the cache is emptied every few batches.
_EMPTY_CACHE_EVERY = 20


def _reclaim(i: int) -> None:
    if (i + 1) % _EMPTY_CACHE_EVERY == 0:
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()


def chat_messages(user: str, system: str | None = None) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def prompt_text(tokenizer, user: str, system: str | None = None,
                chat_kwargs: dict | None = None) -> str:
    """Render the chat template with the generation prompt.

    The tokenizer's stashed flags (load_model sets enable_thinking=False for Qwen3 and Qwen3.5, which
    prefills an empty think block) merge with `chat_kwargs`; the explicit ones win. With no system
    message the Qwen2.5 template inserts its default system prompt, for base and organism alike.
    """
    default = getattr(tokenizer, "_persona_chat_kwargs", None)
    merged = {**(default or {}), **(chat_kwargs or {})}
    return tokenizer.apply_chat_template(
        chat_messages(user, system), tokenize=False, add_generation_prompt=True,
        **merged,
    )


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompts: list[dict],
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_new_tokens: int = 600,
    chat_kwargs: dict | None = None,
    batch_size: int = 8,
    intervention=None,
    seed: int | None = None,
    progress: bool = True,
) -> list[str]:
    """Sample one response per prompt dict {user, system?}. Returns the response texts.

    The seed sets torch's global RNG once, before all batches, so outputs repeat only for an
    identical prompt list, order and batch size.
    """
    if seed is not None:
        torch.manual_seed(seed)
    texts = [prompt_text(tokenizer, p["user"], p.get("system"), chat_kwargs)
             for p in prompts]
    # Left padding, so that a positions="last" edit hits each row's final prompt token at prefill.
    tokenizer.padding_side = "left"
    out_texts: list[str] = []
    ctx = intervention if intervention is not None else nullcontext()
    rng = range(0, len(texts), batch_size)
    if progress:
        rng = tqdm(rng, desc="generate", total=(len(texts) + batch_size - 1) // batch_size)
    with ctx:
        for bi, i in enumerate(rng):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            gen = model.generate(
                **enc,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p if temperature > 0 else None,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            new = gen[:, enc["input_ids"].shape[1]:]
            out_texts.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
            del enc, gen, new
            _reclaim(bi)
    return [t.strip() for t in out_texts]
