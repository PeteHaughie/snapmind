import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestCorpusHashLock:
    def test_all_corpus_entries_have_valid_hashes(self):
        benchmark = load_script("benchmark_script_under_test", "scripts/benchmark.py")
        entries = benchmark.load_corpus()
        assert len(entries) == 6
        for entry in entries:
            assert entry["sha256"] == benchmark.prompt_sha256(entry["prompt"])

    def test_tampered_corpus_entry_raises(self, tmp_path, monkeypatch):
        benchmark = load_script("benchmark_script_under_test", "scripts/benchmark.py")
        corpus = json.loads((ROOT / "docs" / "benchmarks" / "corpus.json").read_text())
        corpus["entries"][0]["prompt"] = corpus["entries"][0]["prompt"] + " tampered"
        tampered = tmp_path / "corpus.json"
        tampered.write_text(json.dumps(corpus))
        monkeypatch.setattr(benchmark, "CORPUS_PATH", tampered)
        with pytest.raises(ValueError, match="hash lock"):
            benchmark.load_corpus()


class TestABComparison:
    def test_clear_difference_is_reported(self):
        ab = load_script("bench_ab_under_test", "scripts/bench_ab.py")
        res = ab.compare_metric("decode_tok_per_sec", [10.0, 10.0, 10.0], [12.0, 12.0, 12.0])
        assert res.base_median == 10.0
        assert res.candidate_median == 12.0
        assert res.delta == 2.0
        assert res.noise == 0.0
        assert res.below_noise is False
        assert res.relative_delta == pytest.approx(0.2)

    def test_small_difference_is_below_noise(self):
        ab = load_script("bench_ab_under_test", "scripts/bench_ab.py")
        res = ab.compare_metric("prefill_ttft_ms", [10.0, 10.1, 9.9], [10.2, 10.4, 10.0])
        assert res.noise == pytest.approx(0.2)
        assert res.delta == pytest.approx(0.2)
        assert res.below_noise is True

    def test_reported_interval_widens_noise(self):
        ab = load_script("bench_ab_under_test", "scripts/bench_ab.py")
        res = ab.compare_metric("prefill_ttft_ms", [10.0], [10.5], interval=1.0)
        assert res.noise == 1.0
        assert res.below_noise is True

    def test_empty_input_raises(self):
        ab = load_script("bench_ab_under_test", "scripts/bench_ab.py")
        with pytest.raises(ValueError):
            ab.compare_metric("m", [], [1.0])
