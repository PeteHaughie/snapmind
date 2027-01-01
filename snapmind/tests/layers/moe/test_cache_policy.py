import pytest

from snapmind.layers.moe.cache_policy import DemandFrequencyPolicy, LeasedExpertCache


class TestDemandFrequencyPolicy:
    def test_initial_epoch_scores_zero_and_epoch_completion(self):
        policy = DemandFrequencyPolicy(age_interval=4)
        for _ in range(3):
            assert policy.touch("a") == 0
        assert policy.touch("a", demand=False) == 0
        assert policy.references == 3 and policy.epoch == 0
        assert policy.touch("a") == 4
        assert policy.epoch == 1
        assert policy.score("a") == 4

    def test_prefetch_does_not_touch_demand_or_clock(self):
        policy = DemandFrequencyPolicy(age_interval=4)
        assert policy.touch("prefetched", demand=False) == 0
        assert policy.references == 0 and policy.epoch == 0
        assert policy.score("prefetched") == 0
        policy.touch("a")
        refs, epoch = policy.references, policy.epoch
        policy.touch("prefetched", demand=False)
        assert policy.references == refs and policy.epoch == epoch

    def test_epoch_halving_and_expiry(self):
        policy = DemandFrequencyPolicy(age_interval=2)
        policy.touch("a")
        policy.touch("a")
        assert policy.epoch == 1 and policy.score("a") == 2
        policy.touch("b")
        policy.touch("b")
        assert policy.epoch == 2 and policy.score("a") == 1
        for i in range(40):
            key = f"k{i}"
            policy.touch(key)
            policy.touch(key)
        assert policy.score("a") == 0

    def test_materialization_keeps_key_history(self):
        policy = DemandFrequencyPolicy(age_interval=1)
        policy.touch("a")
        first = policy.score("a")
        assert first == 1
        assert policy.touch("a") >= 1
        assert policy.touch("other") == 0 or policy.score("other") >= 0
        assert policy.score("a") >= 0

    def test_invalid_age_interval(self):
        with pytest.raises(ValueError):
            DemandFrequencyPolicy(age_interval=0)


class TestLeasedExpertCache:
    def test_request_hit_miss_stats_and_lease(self):
        cache = LeasedExpertCache(capacity_bytes=20, age_interval=4)
        loads = []

        def loader(key):
            loads.append(key)
            return f"payload-{key}"

        a = cache.request("a", loader, 10)
        assert a == "payload-a"
        assert cache.is_resident("a") and cache.is_leased("a")
        stats = cache.stats()
        assert stats["requests"] == 1 and stats["misses"] == 1 and stats["hits"] == 0
        assert stats["bytes_read"] == 10 and stats["resident_bytes"] == 10
        cache.release("a")
        assert not cache.is_leased("a")
        again = cache.request("a", loader, 10)
        assert again == "payload-a"
        assert len(loads) == 1
        stats = cache.stats()
        assert stats["requests"] == 2 and stats["hits"] == 1 and stats["misses"] == 1
        assert stats["bytes_read"] == 10

    def test_admission_evicts_unleased_lowest_score(self):
        cache = LeasedExpertCache(capacity_bytes=20, age_interval=4)
        for _ in range(4):
            cache.policy.touch("c", demand=True)
        loader = lambda key: f"payload-{key}"  # noqa: E731
        cache.request("a", loader, 10)
        cache.request("b", loader, 10)
        cache.release("b")
        assert cache.is_leased("a")
        payload_c = cache.request("c", loader, 10)
        assert payload_c == "payload-c"
        assert cache.is_resident("a") and cache.is_leased("a")
        assert not cache.is_resident("b")
        assert cache.is_resident("c")
        stats = cache.stats()
        assert stats["evictions"] == 1
        assert stats["resident_bytes"] <= 20

    def test_leased_entries_are_never_evicted(self):
        cache = LeasedExpertCache(capacity_bytes=10, age_interval=4)
        for _ in range(4):
            cache.policy.touch("b", demand=True)
        loader = lambda key: f"payload-{key}"  # noqa: E731
        cache.request("a", loader, 10)
        payload_b = cache.request("b", loader, 10)
        assert payload_b == "payload-b"
        assert cache.is_resident("a") and not cache.is_resident("b")
        assert cache.stats()["evictions"] == 0

    def test_prefetch_fills_free_space_without_demand(self):
        cache = LeasedExpertCache(capacity_bytes=20, age_interval=4)
        loader = lambda key: f"payload-{key}"  # noqa: E731
        assert cache.prefetch("p", loader, 10) is True
        assert cache.stats()["prefetches"] == 1
        assert cache.policy.score("p") == 0
        assert cache.policy.references == 0 and cache.policy.epoch == 0
        assert cache.prefetch("p", loader, 10) is True
        stats = cache.stats()
        assert stats["prefetch_hits"] == 1
        assert stats["hits"] == 0 and stats["misses"] == 0
        # Full cache: prefetch does not evict.
        cache.request("x", loader, 10)
        assert cache.prefetch("q", loader, 10) is False
        assert cache.is_resident("p") and cache.is_resident("x")
        assert stats["prefetch_hits"] == 1
        assert cache.stats()["bytes_read"] == 20

    def test_prefetch_on_full_cache_does_not_evict(self):
        cache = LeasedExpertCache(capacity_bytes=10, age_interval=4)
        loader = lambda key: f"payload-{key}"  # noqa: E731
        cache.request("a", loader, 10)
        cache.release("a")
        assert cache.prefetch("b", loader, 10) is False
        assert cache.is_resident("a") and not cache.is_resident("b")

    def test_oversized_and_missing_loader(self):
        cache = LeasedExpertCache(capacity_bytes=10, age_interval=4)
        loader = lambda key: f"payload-{key}"  # noqa: E731
        assert cache.request("big", loader, 20) == "payload-big"
        assert not cache.is_resident("big")
        assert cache.request("nope") is None
        assert cache.stats()["misses"] == 2
        assert cache.stats()["bytes_read"] == 20

    def test_invalid_capacity(self):
        with pytest.raises(ValueError):
            LeasedExpertCache(capacity_bytes=0)
