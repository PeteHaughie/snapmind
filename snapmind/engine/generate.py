from collections.abc import AsyncIterator, Sequence
from typing import Any

import torch

from snapmind.core.config import EngineConfig, IndexerConfig, resolved_layer_types
from snapmind.core.registry import INDEXER
from snapmind.engine.decode import decode_step
from snapmind.engine.layer_cache import init_layer_cache_entries
from snapmind.engine.prefill import prefill
from snapmind.engine.speculative import SpeculatorABC, accept_prefix
from snapmind.kv_cache.base import KVCacheABC
from snapmind.kv_cache.prefix import PrefixCache, PrefixCacheUnsupportedError
from snapmind.models.base import BaseModelABC
from snapmind.sampling.base import SamplerABC
from snapmind.tokenizer.base import TokenizerABC


class GenerateEngine:
    def __init__(
        self,
        model: BaseModelABC,
        tokenizer: TokenizerABC,
        sampler: SamplerABC,
        eos_token_id: int | None = None,
        engine_config: EngineConfig | None = None,
        kvcache: KVCacheABC | None = None,
        indexer_config: IndexerConfig | None = None,
        prefix_cache: PrefixCache | None = None,
        speculator: SpeculatorABC | None = None,
        speculative_tokens: int = 4,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.sampler = sampler
        self._prefix_cache = prefix_cache
        self._speculator = speculator
        model_config = getattr(model, "config", None)
        self._layer_specs = resolved_layer_types(model_config) if model_config is not None else ()
        if prefix_cache is not None and any(
            spec.attention != "full_attention" for spec in self._layer_specs
        ):
            raise PrefixCacheUnsupportedError(
                "PrefixCache requires every layer to be full_attention; "
                "models with sliding/linear/no-attention layers are not supported yet"
            )
        self._speculative_tokens = speculative_tokens
        self._eos_token_id = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", 50256)
        self._engine_config = engine_config or EngineConfig()
        if kvcache is not None:
            self._kvcache = kvcache
        else:
            from snapmind.kv_cache.naive import NaiveKVCache

            cfg: Any = self.model.config
            head_dim = cfg.head_dim if getattr(cfg, "head_dim", None) is not None else cfg.d_model // cfg.n_heads
            self._kvcache = NaiveKVCache(
                max_seq_len=cfg.max_seq_len,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                head_dim=head_dim,
            )

        if speculator is not None:
            from snapmind.kv_cache.naive import NaiveKVCache
            from snapmind.sampling.greedy import GreedySampler

            if not isinstance(sampler, GreedySampler):
                raise ValueError("speculative decoding currently supports GreedySampler only")
            if not isinstance(self._kvcache, NaiveKVCache):
                raise ValueError("speculative decoding requires NaiveKVCache (live layer dicts)")

        self._indexer_config = indexer_config
        self._indexer = None
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._hook_states: dict[int, torch.Tensor] = {}

        if indexer_config is not None and indexer_config.indexer_type:
            self._indexer = INDEXER.create(
                indexer_config.indexer_type,
                d_model=model.config.d_model,
                n_layers=model.config.n_layers,
                kv_lora_rank=indexer_config.kv_lora_rank,
            )
            self._register_hooks(indexer_config.indexer_layers)

    def _register_hooks(self, layer_indices: tuple[int, ...]) -> None:
        self._hook_states.clear()
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        def make_hook(layer_idx: int):
            def hook(_module, _input, output):
                self._hook_states[layer_idx] = output[0, -1, :].detach().clone()
            return hook

        layers: Sequence[Any] = self.model.layers  # type: ignore[assignment]
        for idx in layer_indices:
            if idx < len(layers):
                handle = layers[idx].register_forward_hook(make_hook(idx))
                self._hooks.append(handle)

    def _run_indexer(self, step: int, chunk_size: int = 64) -> None:
        if self._indexer is None:
            return
        if not self._hook_states:
            return
        n_chunks = max(1, step // chunk_size)
        chunk_ids = list(range(n_chunks))
        scores = self._indexer.score(self._hook_states, chunk_ids)
        if hasattr(self._kvcache, "score_and_repage"):
            threshold = getattr(self._indexer_config, "score_threshold", 0.5)
            self._kvcache.score_and_repage(scores, threshold=threshold)

    def _make_kv_cache(self) -> dict:
        self._kvcache.reset()
        kv = self._kvcache.layer_dicts()
        if not self._layer_specs:
            return kv
        if any(spec.attention == "linear_attention" for spec in self._layer_specs) and not getattr(
            self._kvcache, "supports_layer_state", False
        ):
            raise TypeError(
                f"{type(self._kvcache).__name__} does not support fixed-state layers "
                "(linear_attention); use a cache with supports_layer_state=True (e.g. NaiveKVCache)"
            )
        return init_layer_cache_entries(self.model, kv, batch_size=1)

    def _prefill_suffix(
        self,
        model: Any,
        suffix_ids: Sequence[int],
        kv_cache: dict,
        start_pos: int,
        device: torch.device,
        loop_count: int | None = None,
    ) -> torch.Tensor:
        """Prefill suffix tokens in one masked pass on top of an adopted prefix KV state."""
        model.eval()
        suffix = list(suffix_ids)
        kwargs: dict = {
            "kv_cache": kv_cache,
            "position_ids": torch.arange(start_pos, start_pos + len(suffix), device=device).unsqueeze(0),
        }
        if loop_count is not None:
            kwargs["loop_count"] = loop_count
        with torch.no_grad():
            suffix_tensor = torch.tensor([suffix], dtype=torch.long, device=device)
            logits = model(suffix_tensor, **kwargs)
        return logits[:, -1, :]

    def _forward_token(
        self,
        token_id: int,
        kv_cache: dict,
        position: int,
        device: torch.device,
        loop_count: int | None = None,
    ) -> torch.Tensor:
        self.model.eval()
        kwargs: dict = {
            "kv_cache": kv_cache,
            "position_ids": torch.tensor([position], device=device),
        }
        if loop_count is not None:
            kwargs["loop_count"] = loop_count
        with torch.no_grad():
            token_tensor = torch.tensor([[token_id]], dtype=torch.long, device=device)
            logits = self.model(token_tensor, **kwargs)
        return logits[:, -1, :]

    async def _speculative_loop(
        self,
        kv_cache: dict,
        input_ids: list[int],
        next_token_id: int,
        step: int,
        device: torch.device,
        max_tokens: int,
        temperature: float,
        sampler_kwargs: dict,
        loop_count: int | None = None,
    ) -> AsyncIterator[str]:
        assert self._speculator is not None
        emitted = 0
        context_ids = list(input_ids)
        while emitted < max_tokens:
            if next_token_id == self._eos_token_id:
                break
            yield self.tokenizer.decode([next_token_id])
            context_ids.append(next_token_id)
            emitted += 1
            if emitted >= max_tokens:
                break

            base_logits = self._forward_token(
                next_token_id, kv_cache, step, device, loop_count=loop_count
            )
            step += 1
            k = min(self._speculative_tokens, max_tokens - emitted)
            proposals = [int(t) for t in self._speculator.propose(context_ids, k)][:k]
            if not proposals:
                sampled = self.sampler.sample(base_logits[0, :], temperature=temperature, **sampler_kwargs)
                next_token_id = int(sampled.item())
                continue

            k = len(proposals)
            from snapmind.kv_cache.base import CheckpointableKVCacheABC

            cache = self._kvcache
            assert isinstance(cache, CheckpointableKVCacheABC)
            advanced = cache.advance()
            try:
                self.model.eval()
                with torch.no_grad():
                    proposal_tokens = torch.tensor([proposals], dtype=torch.long, device=device)
                    position_ids = torch.arange(step, step + k, device=device).unsqueeze(0)
                    verify_kwargs: dict = {"kv_cache": kv_cache, "position_ids": position_ids}
                    if loop_count is not None:
                        verify_kwargs["loop_count"] = loop_count
                    verify_logits = self.model(proposal_tokens, **verify_kwargs)
                target_ids = [
                    int(self.sampler.sample(base_logits[0, :], temperature=temperature, **sampler_kwargs).item())
                ]
                target_ids.extend(
                    int(self.sampler.sample(verify_logits[0, j, :], temperature=temperature, **sampler_kwargs).item())
                    for j in range(k - 1)
                )
                bonus = int(
                    self.sampler.sample(verify_logits[0, k - 1, :], temperature=temperature, **sampler_kwargs).item()
                )
                stop_ids = {self._eos_token_id} if self._eos_token_id is not None else set()
                accepted_n = accept_prefix(proposals, target_ids, stop_token_ids=stop_ids)
            except BaseException:
                advanced.abort()
                raise

            if accepted_n == k:
                advanced.commit()
                accepted = proposals
                next_token_id = bonus
                step += k
            else:
                advanced.abort()
                kv_cache = cache.layer_dicts()
                accepted = proposals[:accepted_n]
                next_token_id = target_ids[accepted_n]
                for offset, tok in enumerate(accepted):
                    self._forward_token(
                        tok, kv_cache, step + offset, device, loop_count=loop_count
                    )
                step += accepted_n

            for tok in accepted:
                if emitted >= max_tokens or tok == self._eos_token_id:
                    break
                yield self.tokenizer.decode([tok])
                context_ids.append(tok)
                emitted += 1

    async def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        loop_count: int | None = None,
        **sampler_kwargs,
    ) -> AsyncIterator[str]:
        if max_tokens is None:
            max_tokens = self._engine_config.max_tokens
        effective_loop = loop_count if loop_count is not None else self._engine_config.loop_count
        reset = getattr(self.sampler, "reset", None)
        if callable(reset):
            reset()
        kv_cache = self._make_kv_cache()
        input_ids = [int(t) for t in self.tokenizer.encode(prompt)]
        device = next(self.model.parameters()).device

        handle = None
        matched_len = 0
        if self._prefix_cache is not None:
            # Keep at least one suffix token so the model produces next-token logits.
            max_match = max(0, (len(input_ids) - 1) // self._prefix_cache.block_size * self._prefix_cache.block_size)
            handle = self._prefix_cache.acquire(input_ids, max_tokens=max_match)
            matched_len = handle.matched_tokens
            if matched_len:
                for layer_idx, layer_kv in self._prefix_cache.gather(handle).items():
                    if layer_idx in kv_cache:
                        kv_cache[layer_idx]["k"] = layer_kv["k"]
                        kv_cache[layer_idx]["v"] = layer_kv["v"]

        try:
            if matched_len == 0:
                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
                last_logits, _ = prefill(
                    self.model, input_tensor, kv_cache, loop_count=effective_loop
                )
            else:
                last_logits = self._prefill_suffix(
                    self.model,
                    input_ids[matched_len:],
                    kv_cache,
                    matched_len,
                    device,
                    loop_count=effective_loop,
                )
            if self._prefix_cache is not None:
                self._prefix_cache.commit(input_ids, kv_cache)
        finally:
            if handle is not None:
                self._prefix_cache.release(handle)  # type: ignore[union-attr]

        sampled = self.sampler.sample(last_logits[0, :], temperature=temperature, **sampler_kwargs)
        next_token_id = int(sampled.item())

        step = len(input_ids)

        interval = getattr(self._indexer_config, "indexer_interval", 0) if self._indexer_config else 0
        if interval > 0:
            self._run_indexer(step)

        if self._speculator is not None:
            async for token in self._speculative_loop(
                kv_cache,
                input_ids,
                next_token_id,
                step,
                device,
                max_tokens,
                temperature,
                sampler_kwargs,
                loop_count=effective_loop,
            ):
                yield token
            return

        for _ in range(max_tokens):
            if next_token_id == self._eos_token_id:
                break
            token_str = self.tokenizer.decode([next_token_id])
            yield token_str
            next_token_id = decode_step(
                self.model,
                next_token_id,
                kv_cache,
                self.sampler,
                temperature=temperature,
                position_ids=torch.tensor([step], device=device),
                loop_count=effective_loop,
                **sampler_kwargs,
            )
            step += 1

            if interval > 0 and step > 0 and step % interval == 0:
                self._run_indexer(step)
