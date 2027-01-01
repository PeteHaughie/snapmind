# ─── SECTION: Speculative Decoding Engine Helpers ────────
"""Chain drafting and exact verification helpers for speculative decoding.

The JIT drafter is model-agnostic; these helpers show how to wire it to any
SnapMind model exposing ``embed`` and ``lm_head`` (GPT-2, Llama, Mistral) and
handle greedy or temperature speculative sampling with KV-cache rollback.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn

from snapmind.core.registry import VERIFIER
from snapmind.speculative.base import DrafterABC, TrainingPair, VerifierABC


# ─── SECTION: Model Feature Extraction ────────────────────
def forward_with_hidden(
    model: nn.Module,
    tokens: torch.Tensor,
    kv_cache: dict | None = None,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run *model* and return ``(logits, hidden_features)``.

    Hidden features are the inputs to ``model.lm_head`` (final normalized
    hidden states), captured with a forward pre-hook.
    """
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("model must expose lm_head to extract hidden features")
    captured: dict[str, torch.Tensor] = {}

    def pre_hook(_module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        if not args:
            raise RuntimeError("lm_head received no input")
        captured["hidden"] = args[0].detach()

    handle = lm_head.register_forward_pre_hook(pre_hook)
    try:
        logits = model(tokens, kv_cache=kv_cache, position_ids=position_ids)
    finally:
        handle.remove()
    if "hidden" not in captured:
        raise RuntimeError("failed to capture hidden features from lm_head")
    return logits, captured["hidden"]


def trim_kv_cache(kv_cache: dict, length: int) -> None:
    """Truncate all layers' KV cache tensors to *length* sequence positions."""
    if length < 0:
        raise ValueError("length must be non-negative")
    for entry in kv_cache.values():
        for key in ("k", "v"):
            tensor = entry.get(key)
            if tensor is not None:
                entry[key] = tensor[..., :length, :]


def rollback_kv_cache(
    kv_cache: dict,
    pre_lengths: dict[int, int],
    accepted: int,
    window_sizes: dict[int, int] | None = None,
) -> None:
    """Roll a verification cache back to the accepted prefix.

    Assumes the verification forward appended its tokens without evicting
    (sliding-window blocks defer trimming).  For each layer, *pre_lengths* is
    the cache length before verification; kept entries end after the committed
    token plus *accepted* draft tokens.  When a layer has a positive sliding
    *window_size*, only its last ``window_size`` kept entries survive.
    """
    if accepted < 0:
        raise ValueError("accepted must be non-negative")
    for layer_idx, entry in kv_cache.items():
        pre_len = int(pre_lengths.get(layer_idx, 0))
        keep_end = pre_len + 1 + int(accepted)
        window = 0 if window_sizes is None else int(window_sizes.get(layer_idx, 0))
        if window > 0:
            start = max(0, keep_end - window)
        else:
            start = 0
        for key in ("k", "v"):
            tensor = entry.get(key)
            if tensor is not None:
                entry[key] = tensor[..., start:keep_end, :]


# ─── SECTION: Sampling / Verification ─────────────────────
def sample_token(logits: torch.Tensor, temperature: float, generator: torch.Generator | None = None) -> int:
    """Greedy (temperature <= 0) or temperature sampling from 1-D logits."""
    if temperature <= 0:
        return int(logits.argmax(dim=-1).item())
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def draft_chain(
    drafter: DrafterABC,
    parent_features: torch.Tensor,
    first_token: int,
    max_tokens: int,
    head: nn.Module,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[torch.Tensor | None]]:
    """Draft up to *max_tokens* tokens from the drafter and target output head.

    Returns ``(tokens, probs)`` where ``probs`` contains the draft distribution
    used at each position for temperature > 0 (``None`` for greedy).
    """
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    tokens: list[int] = []
    probs: list[torch.Tensor | None] = []
    if max_tokens == 0:
        return tokens, probs
    features = drafter.predict_features(parent_features, first_token)
    head_dtype = getattr(getattr(head, "weight", None), "dtype", None)
    head_device = getattr(getattr(head, "weight", None), "device", None)
    for i in range(max_tokens):
        head_input = features
        if head_dtype is not None and torch.is_tensor(head_input):
            head_input = head_input.to(device=head_device, dtype=head_dtype)
        logits = head(head_input)
        if logits.ndim != 1:
            logits = logits.reshape(-1)
        if temperature > 0:
            q = torch.softmax(logits / temperature, dim=-1)
            token = int(torch.multinomial(q, 1, generator=generator).item())
            probs.append(q.detach())
        else:
            token = int(logits.argmax(dim=-1).item())
            probs.append(None)
        tokens.append(token)
        if i + 1 < max_tokens:
            features = drafter.predict_features(features, token)
    return tokens, probs


def speculative_verify(
    target_logits: torch.Tensor,
    draft_tokens: Sequence[int],
    draft_probs: Sequence[torch.Tensor | None],
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Verify a draft chain against target logits.

    ``target_logits`` has shape ``(gamma + 1, vocab)``: row *i* verifies
    ``draft_tokens[i]`` and the last row yields the bonus token after all
    drafts are accepted.  Returns ``(accepted_count, corrected_token)``.
    """
    gamma = len(draft_tokens)
    if target_logits.ndim != 2 or target_logits.shape[0] != gamma + 1:
        raise ValueError("target_logits must have shape (len(draft_tokens) + 1, vocab)")
    if len(draft_probs) != gamma:
        raise ValueError("draft_probs length must equal draft_tokens length")

    if temperature <= 0:
        for i, y in enumerate(draft_tokens):
            target_token = int(target_logits[i].argmax(dim=-1).item())
            if int(y) == target_token:
                continue
            return i, target_token
        return gamma, int(target_logits[gamma].argmax(dim=-1).item())

    for i, y in enumerate(draft_tokens):
        q = draft_probs[i]
        if q is None:
            raise ValueError("draft_probs must be provided for temperature sampling")
        p = torch.softmax(target_logits[i] / temperature, dim=-1)
        py = float(p[int(y)].item())
        qy = max(float(q[int(y)].item()), 1e-12)
        accept_prob = min(1.0, py / qy)
        u = float(torch.rand((), device=p.device, generator=generator).item())
        if u < accept_prob:
            continue
        residual = torch.clamp(p - q, min=0.0)
        total = float(residual.sum().item())
        if total <= 0.0:
            residual = p
            total = float(residual.sum().item())
        corrected = int(torch.multinomial(residual / total, 1, generator=generator).item())
        return i, corrected
    bonus = torch.softmax(target_logits[gamma] / temperature, dim=-1)
    return gamma, int(torch.multinomial(bonus, 1, generator=generator).item())


# ─── SECTION: Speculative Generation ──────────────────────
def speculative_generate_tokens(
    model: nn.Module,
    prompt_tokens: Sequence[int] | torch.Tensor,
    max_new_tokens: int,
    drafter: DrafterABC,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
    max_draft_len: int | None = None,
    verifier: VerifierABC | str | None = None,
    verifier_config: Any = None,
) -> list[int]:
    """Generate tokens with chain speculation and online drafter updates.

    With the default ``verifier=None`` (strict verification), ``temperature <= 0``
    performs exact greedy speculative decoding; with an exact drafter update
    rule and causal verification the returned tokens match sequential greedy
    decoding.  For ``temperature > 0`` standard speculative sampling is used,
    preserving the target distribution.

    A custom ``verifier`` (a :class:`VerifierABC` instance or registry key)
    defines its own acceptance behavior and decoding constraints; its
    ``validate_decoding(temperature=...)`` hook is called before prefill.
    Relaxed verifiers such as ``"pend"`` are greedy-only and do not preserve the
    strict greedy-equivalence or target-sampling distribution guarantees above.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if isinstance(prompt_tokens, torch.Tensor):
        prompt_ids = [int(t) for t in prompt_tokens.reshape(-1).tolist()]
    else:
        prompt_ids = [int(t) for t in prompt_tokens]
    if len(prompt_ids) < 2:
        raise ValueError("prompt must contain at least 2 tokens")
    if max_new_tokens == 0:
        return []
    verifier_obj: VerifierABC | None
    if verifier is None:
        verifier_obj = None
    elif isinstance(verifier, str):
        # Ensure built-in verifier registrations exist before resolving a
        # string key in a fresh process.
        import snapmind.speculative.pend  # noqa: F401

        create_kwargs: dict[str, Any] = {}
        if verifier_config is not None:
            create_kwargs["config"] = verifier_config
        verifier_obj = VERIFIER.create(verifier, **create_kwargs)
    else:
        verifier_obj = verifier
    if verifier_obj is not None:
        verifier_obj.validate_decoding(temperature=temperature)

    embed = getattr(model, "embed", None)
    head = getattr(model, "lm_head", None)
    if embed is None or head is None:
        raise ValueError("model must expose embed and lm_head")
    model_config = cast(Any, getattr(model, "config", None))
    if model_config is None:
        raise ValueError("model must expose config")
    n_layers = int(model_config.n_layers)
    device = next(model.parameters()).device
    calibrate = getattr(drafter, "calibrate_prompt", None)
    if calibrate is None:
        raise ValueError("drafter must implement calibrate_prompt for prompt calibration")
    drafter.reset()

    kv_cache: dict = {i: {"k": None, "v": None} for i in range(n_layers)}
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        prefill_logits, prefill_hidden = forward_with_hidden(model, prompt_tensor, kv_cache)

    calibrate(prefill_hidden[0], prompt_ids, embed.weight.detach())
    next_token = sample_token(prefill_logits[0, -1, :], temperature, generator)
    # Detach the final feature from the full prompt storage and release the
    # prefill logits/hidden tensors before decoding starts.
    last_hidden = prefill_hidden[0, -1, :].detach().clone()
    del prefill_logits, prefill_hidden
    seq_len = len(prompt_ids)
    drafter_config = cast(Any, getattr(drafter, "config", None))
    default_draft_len = int(getattr(drafter_config, "draft_length", 6)) if drafter_config is not None else 6
    draft_len = int(max_draft_len) if max_draft_len is not None else default_draft_len
    layers = getattr(model, "layers", None)
    window_sizes = (
        {i: int(getattr(layer, "window_size", 0) or 0) for i, layer in enumerate(layers)}
        if layers is not None
        else {}
    )
    output: list[int] = []

    while len(output) < max_new_tokens:
        output.append(next_token)
        if len(output) >= max_new_tokens:
            break

        remaining = max_new_tokens - len(output)
        # Leave one slot for the correction/bonus token; this also keeps the
        # verification forward within positional capacity when the output fits.
        step_draft_len = min(draft_len, max(0, remaining - 1))
        if step_draft_len > 0:
            draft_tokens, draft_probs = draft_chain(
                drafter,
                last_hidden,
                next_token,
                step_draft_len,
                head,
                temperature=temperature,
                generator=generator,
            )
        else:
            draft_tokens, draft_probs = [], []

        verify_ids = [next_token] + draft_tokens
        verify_tensor = torch.tensor([verify_ids], dtype=torch.long, device=device)
        position_ids = torch.arange(seq_len, seq_len + len(verify_ids), device=device).unsqueeze(0)
        pre_lengths: dict[int, int] = {}
        for layer_idx, entry in kv_cache.items():
            cached_k = entry.get("k")
            pre_lengths[layer_idx] = 0 if cached_k is None else int(cached_k.shape[-2])
            entry["_defer_trim"] = True
        try:
            with torch.no_grad():
                verify_logits, verify_hidden = forward_with_hidden(
                    model, verify_tensor, kv_cache, position_ids=position_ids
                )
        finally:
            for entry in kv_cache.values():
                entry.pop("_defer_trim", None)

        if verifier_obj is None:
            accepted, corrected = speculative_verify(
                verify_logits[0], draft_tokens, draft_probs, temperature=temperature, generator=generator
            )
        else:
            verified = verifier_obj.verify(
                verify_logits[0], draft_tokens, draft_probs, temperature=temperature, generator=generator
            )
            accepted, corrected = verified.accepted, verified.corrected_token

        for tok in draft_tokens[:accepted]:
            if len(output) < max_new_tokens:
                output.append(tok)
        if len(output) >= max_new_tokens:
            break

        old_hidden = last_hidden
        old_token = next_token
        accepted_pairs = [TrainingPair(old_hidden.detach(), old_token, verify_hidden[0, 0].detach())]
        accepted_pairs.extend(
            TrainingPair(verify_hidden[0, j].detach(), draft_tokens[j], verify_hidden[0, j + 1].detach())
            for j in range(accepted)
        )
        rejected_pairs = [
            TrainingPair(verify_hidden[0, j].detach(), draft_tokens[j], verify_hidden[0, j + 1].detach())
            for j in range(accepted, len(draft_tokens))
        ]
        drafter.update(accepted_pairs, rejected_pairs)

        new_seq_len = seq_len + 1 + accepted
        rollback_kv_cache(kv_cache, pre_lengths, accepted, window_sizes)
        last_hidden = verify_hidden[0, accepted, :].detach().clone()
        del verify_logits, verify_hidden, accepted_pairs, rejected_pairs
        seq_len = new_seq_len
        next_token = corrected

    return output


# ─── ENDSECTION: Speculative Decoding Engine Helpers ──────
