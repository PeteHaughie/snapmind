import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from snapmind.kv_cache.prefix import PrefixCache


def make_kv(seq_len: int, n_layers: int = 2, n_heads: int = 2, head_dim: int = 4, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {
        i: {
            "k": torch.randn(1, n_heads, seq_len, head_dim, generator=gen),
            "v": torch.randn(1, n_heads, seq_len, head_dim, generator=gen),
        }
        for i in range(n_layers)
    }


class TestPrefixCacheLookup:
    def test_only_complete_blocks_match(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(10))
        assert cache.commit(tokens, make_kv(10)) == 2

        handle = cache.acquire(tokens)
        assert handle.matched_tokens == 8
        cache.release(handle)

        short = cache.acquire(tokens[:3])
        assert short.matched_tokens == 0
        cache.release(short)

    def test_longer_request_matches_short_prefix(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(8))
        cache.commit(tokens, make_kv(8))

        handle = cache.acquire(tokens + [99, 100, 101])
        assert handle.matched_tokens == 8
        cache.release(handle)

    def test_divergent_request_misses(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        cache.commit(list(range(8)), make_kv(8))
        handle = cache.acquire([100 + i for i in range(8)])
        assert handle.matched_tokens == 0
        cache.release(handle)

    def test_acquire_max_tokens_caps_match(self):
        cache = PrefixCache(block_size=2, max_blocks=16)
        cache.commit(list(range(12)), make_kv(12))
        handle = cache.acquire(list(range(12)), max_tokens=5)
        assert handle.matched_tokens == 4  # only complete blocks within the cap
        cache.release(handle)

    def test_gather_matches_committed_slices(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(8))
        kv = make_kv(8)
        cache.commit(tokens, kv)
        handle = cache.acquire(tokens)
        gathered = cache.gather(handle)
        for layer_idx in kv:
            assert torch.allclose(gathered[layer_idx]["k"], kv[layer_idx]["k"][..., :8, :])
            assert torch.allclose(gathered[layer_idx]["v"], kv[layer_idx]["v"][..., :8, :])
        cache.release(handle)

    def test_stats_count_hits_and_saved_tokens(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(8))
        cache.commit(tokens, make_kv(8))
        h1 = cache.acquire(tokens)
        h2 = cache.acquire(tokens)
        cache.release(h1)
        cache.release(h2)
        stats = cache.stats()
        assert stats["lookups"] == 2
        assert stats["hits"] == 2
        assert stats["saved_tokens"] == 16
        assert stats["blocks"] == 2


class TestPrefixCacheSharing:
    def test_matched_blocks_are_shared_by_reference(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(8))
        cache.commit(tokens, make_kv(8))
        h1 = cache.acquire(tokens)
        h2 = cache.acquire(tokens)
        assert h1.blocks[0] is h2.blocks[0]
        assert h1.blocks[0].kv[0]["k"].data_ptr() == h2.blocks[0].kv[0]["k"].data_ptr()
        # Neither holder is copied into a new block.
        cache.release(h1)
        cache.release(h2)

    def test_divergent_sequences_share_only_common_prefix(self):
        cache = PrefixCache(block_size=4, max_blocks=16)
        a = list(range(12))
        b = list(range(4)) + [100 + i for i in range(8)]
        cache.commit(a, make_kv(12, seed=1))

        # Before B is committed, it can only adopt A's shared first block.
        miss = cache.acquire(b)
        assert miss.matched_tokens == 4
        cache.release(miss)

        cache.commit(b, make_kv(12, seed=2))
        ha = cache.acquire(a)
        hb = cache.acquire(b)
        assert ha.matched_tokens == 12
        assert hb.matched_tokens == 12
        assert ha.blocks[0] is hb.blocks[0]
        assert ha.blocks[1] is not hb.blocks[1]
        ga = cache.gather(ha)
        gb = cache.gather(hb)
        assert torch.allclose(ga[0]["k"][..., :4, :], gb[0]["k"][..., :4, :])
        cache.release(ha)
        cache.release(hb)

    def test_release_is_idempotent(self):
        cache = PrefixCache(block_size=4, max_blocks=8)
        tokens = list(range(4))
        cache.commit(tokens, make_kv(4))
        handle = cache.acquire(tokens)
        cache.release(handle)
        cache.release(handle)
        assert handle.blocks[0].refcount == 0


class TestPrefixCacheEviction:
    def test_pinned_blocks_are_not_evicted(self):
        cache = PrefixCache(block_size=2, max_blocks=2)
        a = [1, 2, 3, 4]
        cache.commit(a, make_kv(4))
        pinned = cache.acquire(a)
        assert pinned.matched_tokens == 4

        b = [9, 8, 7, 6]
        cache.commit(b, make_kv(4))
        # Pinned A blocks survive; unpinned B blocks cannot fit and are evicted.
        assert cache.stats()["blocks"] <= 2
        other = cache.acquire(a)
        assert other.matched_tokens == 4
        cache.release(other)
        cache.release(pinned)

    def test_higher_worth_block_survives_eviction(self):
        cache = PrefixCache(block_size=2, max_blocks=2)
        a, b, c = [1, 2], [3, 4], [5, 6]
        cache.commit(a, make_kv(2, seed=1))
        cache.commit(b, make_kv(2, seed=2))
        for _ in range(5):
            h = cache.acquire(a)
            cache.release(h)
        cache.commit(c, make_kv(2, seed=3))

        ha = cache.acquire(a)
        hb = cache.acquire(b)
        hc = cache.acquire(c)
        assert ha.matched_tokens == 2  # high-hit block survives
        assert hc.matched_tokens == 2
        assert hb.matched_tokens == 0  # oldest cold leaf evicted
        for h in (ha, hb, hc):
            cache.release(h)

    def test_eviction_preserves_reachable_prefix(self):
        cache = PrefixCache(block_size=2, max_blocks=2)
        tokens = list(range(6))
        cache.commit(tokens, make_kv(6))
        # Over capacity: the leaf (last block) is evicted, parent blocks stay reachable.
        handle = cache.acquire(tokens)
        assert handle.matched_tokens == 4
        cache.release(handle)

    def test_no_eviction_when_all_pinned(self):
        cache = PrefixCache(block_size=2, max_blocks=1)
        tokens = list(range(4))
        cache.commit(tokens, make_kv(4))
        handle = cache.acquire(tokens)
        cache.commit([9, 9, 9, 9], make_kv(4, seed=5))
        assert cache.stats()["blocks"] <= 2  # cannot go below pinned blocks
        cache.release(handle)


def make_kv_for_tokens(tokens: list[int], n_layers: int = 2, n_heads: int = 2, head_dim: int = 4) -> dict:
    """Deterministic KV where each position depends only on its token id."""
    seq_len = max(len(tokens), 1)
    ids = torch.tensor(tokens if tokens else [0], dtype=torch.float32).view(1, 1, seq_len, 1)
    head = torch.arange(n_heads, dtype=torch.float32).view(1, n_heads, 1, 1)
    dim = torch.arange(head_dim, dtype=torch.float32).view(1, 1, 1, head_dim)
    return {
        layer: {
            "k": (ids + 0.01 * head + 0.001 * dim + layer).expand(1, n_heads, seq_len, head_dim).clone(),
            "v": (2 * ids + 0.02 * head + 0.002 * dim + layer).expand(1, n_heads, seq_len, head_dim).clone(),
        }
        for layer in range(n_layers)
    }


class TestPrefixCacheProperties:
    @given(
        block_size=st.integers(min_value=1, max_value=4),
        n_tokens=st.integers(min_value=0, max_value=12),
    )
    @settings(max_examples=30)
    def test_match_is_block_aligned_and_bounded(self, block_size, n_tokens):
        cache = PrefixCache(block_size=block_size, max_blocks=32)
        tokens = list(range(n_tokens))
        cache.commit(tokens, make_kv(max(n_tokens, 1)))
        handle = cache.acquire(tokens)
        assert handle.matched_tokens % block_size == 0
        assert handle.matched_tokens <= n_tokens
        cache.release(handle)

    @given(
        block_size=st.integers(min_value=1, max_value=3),
        common=st.integers(min_value=0, max_value=9),
        tail_a=st.integers(min_value=0, max_value=5),
        tail_b=st.integers(min_value=0, max_value=5),
    )
    @settings(max_examples=25)
    def test_shared_prefix_has_no_token_leak(self, block_size, common, tail_a, tail_b):
        cache = PrefixCache(block_size=block_size, max_blocks=64)
        prefix = list(range(common))
        a = prefix + [100 + i for i in range(tail_a)]
        b = prefix + [200 + i for i in range(tail_b)]
        kv_a = make_kv_for_tokens(a)
        kv_b = make_kv_for_tokens(b)
        cache.commit(a, kv_a)
        cache.commit(b, kv_b)

        ha = cache.acquire(a)
        hb = cache.acquire(b)
        ga = cache.gather(ha)
        gb = cache.gather(hb)
        common_aligned = (common // block_size) * block_size
        assert ha.matched_tokens >= common_aligned
        assert hb.matched_tokens >= common_aligned
        if common_aligned:
            assert torch.allclose(ga[0]["k"][..., :common_aligned, :], gb[0]["k"][..., :common_aligned, :])
            assert torch.allclose(ga[0]["k"][..., :common_aligned, :], kv_a[0]["k"][..., :common_aligned, :])
        # Each side's matched tensor equals its own committed KV (no token leak).
        if ha.matched_tokens:
            n = ha.matched_tokens
            assert torch.allclose(ga[0]["k"][..., :n, :], kv_a[0]["k"][..., :n, :])
        if hb.matched_tokens:
            n = hb.matched_tokens
            assert torch.allclose(gb[0]["k"][..., :n, :], kv_b[0]["k"][..., :n, :])
        cache.release(ha)
        cache.release(hb)
