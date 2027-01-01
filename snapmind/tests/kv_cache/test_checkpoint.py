import pytest
import torch

from snapmind.kv_cache.naive import NaiveKVCache
from snapmind.kv_cache.paged import PagedKVCache


def make_cache(kind: str):
    if kind == "naive":
        return NaiveKVCache(max_seq_len=64, n_layers=2, n_heads=2, head_dim=4)
    return PagedKVCache(max_seq_len=64, n_layers=2, n_heads=2, head_dim=4, block_size=4)


def kv(length: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return (
        torch.randn(1, 2, length, 4, generator=gen),
        torch.randn(1, 2, length, 4, generator=gen),
    )


@pytest.mark.parametrize("kind", ["naive", "paged"])
class TestCheckpointableKVCaches:
    def test_snapshot_restore_round_trip(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)
        snap = cache.snapshot()

        k2, v2 = kv(3, seed=2)
        cache.store(0, k2, v2, 4)
        cache.restore(snap)

        k_out, v_out = cache.fetch(0)
        assert k_out.shape[-2] == 4
        assert torch.allclose(k_out, k1)
        assert torch.allclose(v_out, v1)

    def test_advance_commit_persists(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)

        with cache.advance():
            k2, v2 = kv(2, seed=2)
            cache.store(0, k2, v2, 4)

        k_out, _ = cache.fetch(0)
        assert k_out.shape[-2] == 6

    def test_advance_abort_on_exception_restores(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)

        with pytest.raises(ValueError):
            with cache.advance():
                k2, v2 = kv(2, seed=2)
                cache.store(0, k2, v2, 4)
                raise ValueError("rejected")

        k_out, v_out = cache.fetch(0)
        assert k_out.shape[-2] == 4
        assert torch.allclose(k_out, k1)
        assert torch.allclose(v_out, v1)

    def test_advance_explicit_abort_restores(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)

        with cache.advance() as adv:
            k2, v2 = kv(2, seed=2)
            cache.store(0, k2, v2, 4)
            adv.abort()

        k_out, _ = cache.fetch(0)
        assert k_out.shape[-2] == 4
        assert torch.allclose(k_out, k1)

    def test_fork_is_independent(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)
        snap = cache.snapshot()
        forked = cache.fork(snap)

        k2, v2 = kv(3, seed=2)
        cache.store(0, k2, v2, 4)
        cache.restore(forked)
        k_out, _ = cache.fetch(0)
        assert k_out.shape[-2] == 4
        assert torch.allclose(k_out, k1)

        # Mutating after restoring the fork does not alter the fork handle.
        cache.store(0, k2, v2, 4)
        cache.restore(forked)
        k_out2, _ = cache.fetch(0)
        assert k_out2.shape[-2] == 4

    def test_snapshot_inside_advance_raises(self, kind):
        cache = make_cache(kind)
        with cache.advance():
            with pytest.raises(RuntimeError):
                cache.snapshot()

    def test_nested_advance_raises(self, kind):
        cache = make_cache(kind)
        with cache.advance():
            with pytest.raises(RuntimeError):
                with cache.advance():
                    pass

    def test_cache_usable_after_abort(self, kind):
        cache = make_cache(kind)
        k1, v1 = kv(4, seed=1)
        cache.store(0, k1, v1, 0)
        with pytest.raises(RuntimeError):
            with cache.advance():
                k2, v2 = kv(2, seed=2)
                cache.store(0, k2, v2, 4)
                raise RuntimeError("boom")

        # Advance flag was cleared; a new advance can start.
        with cache.advance():
            k3, v3 = kv(1, seed=3)
            cache.store(0, k3, v3, 4)
        k_out, _ = cache.fetch(0)
        assert k_out.shape[-2] == 5
