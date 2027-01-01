#!/usr/bin/env python3
"""
Benchmark runner for KV cache performance measurement.

Usage:
    python scripts/benchmark.py                              # GPT-2 tiny, all prompts
    python scripts/benchmark.py --model tinyllama            # TinyLlama arch, random weights
    python scripts/benchmark.py --seq-lens 16 64 256         # Custom lengths
    python scripts/benchmark.py --output results/run1.tsv    # Save to file
    python scripts/benchmark.py --warmup 3 --samples 5       # More precise timing
"""

import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import snapmind.models.gpt2  # noqa: F401
import snapmind.models.llama  # noqa: F401
import snapmind.models.mistral  # noqa: F401
from snapmind.core.architecture import ARCHITECTURE
from snapmind.core.config import ModelConfig
from snapmind.engine.decode import decode_step
from snapmind.engine.prefill import prefill
from snapmind.sampling.greedy import GreedySampler
from snapmind.tokenizer.hf import HFTokenizer

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS_PATH = REPO_ROOT / "docs" / "benchmarks" / "corpus.json"
AB_METRICS = ("prefill_ttft_ms", "decode_tok_per_sec", "cache_memory_mb")


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def load_corpus() -> list[dict]:
    with open(CORPUS_PATH) as f:
        data = json.load(f)
    entries = data["entries"]
    for entry in entries:
        expected = entry.get("sha256")
        if expected is None:
            raise ValueError(f"corpus entry '{entry.get('name')}' is missing a sha256 hash lock")
        actual = prompt_sha256(entry["prompt"])
        if actual != expected:
            raise ValueError(
                f"corpus entry '{entry.get('name')}' failed hash lock: expected {expected}, got {actual}"
            )
    return entries


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def build_model(model_name: str) -> tuple[torch.nn.Module, ModelConfig]:
    arch = ARCHITECTURE.get(model_name)
    cfg = ModelConfig(**arch.default_config)
    model: torch.nn.Module = arch.model_cls(cfg)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    model.eval()
    return model, cfg


def measure_prefill(
    model: torch.nn.Module, input_ids: torch.Tensor
) -> tuple[torch.Tensor, float, dict, float]:
    config: Any = getattr(model, "config")
    kv_cache = {i: {"k": None, "v": None} for i in range(config.n_layers)}
    t0 = time.perf_counter()
    logits, ttft = prefill(model, input_ids, kv_cache)
    t1 = time.perf_counter()
    return logits, ttft, kv_cache, (t1 - t0)


def measure_decode(
    model: torch.nn.Module,
    kv_cache: dict,
    first_token_id: int,
    sampler: GreedySampler,
    num_steps: int,
    position_offset: int,
) -> float:
    token_id = first_token_id
    device = next(model.parameters()).device
    t0 = time.perf_counter()
    for step in range(num_steps):
        pos = position_offset + step
        token_id = decode_step(
            model,
            token_id,
            kv_cache,
            sampler,
            temperature=1.0,
            position_ids=torch.tensor([pos], device=device),
        )
    t1 = time.perf_counter()
    return (t1 - t0) / num_steps


def measure_cache_memory(kv_cache: dict) -> float:
    total_bytes = 0
    for layer_cache in kv_cache.values():
        k = layer_cache.get("k")
        v = layer_cache.get("v")
        if k is not None:
            total_bytes += k.element_size() * k.numel()
        if v is not None:
            total_bytes += v.element_size() * v.numel()
    return total_bytes / (1024 * 1024)


def run_benchmark(
    model_name: str,
    seq_lens: list[int] | None,
    warmup: int,
    samples: int,
    decode_steps: int,
) -> list[dict]:
    print(f"Building model: {model_name} ...", file=sys.stderr)
    model, cfg = build_model(model_name)
    sampler = GreedySampler()

    try:
        tokenizer = HFTokenizer(model_name=model_name)
    except Exception:
        tokenizer = HFTokenizer(model_name="gpt2")

    device = next(model.parameters()).device
    print(f"  Device: {device}, Parameters: {sum(p.numel() for p in model.parameters()):,}", file=sys.stderr)

    model_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    provenance = {
        "dtype": model_dtype,
        "device": str(device),
        "torch_version": torch.__version__,
        "git_sha": git_sha(),
        "warmup": warmup,
        "samples": samples,
        "decode_steps": decode_steps,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }

    corpus = load_corpus()
    results = []

    for entry in corpus:
        prompt = entry["prompt"]
        input_ids = tokenizer.encode(prompt)
        if isinstance(input_ids, list):
            seq_len = len(input_ids)
        else:
            seq_len = len(input_ids[0]) if hasattr(input_ids, "__len__") else 16

        if seq_lens is not None and seq_len not in seq_lens:
            continue

        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

        for _ in range(warmup):
            _, _, kv_cache, _ = measure_prefill(model, input_tensor)
            first_token = int(sampler.sample(kv_cache[0]["k"][:, :, -1, :].mean(dim=-2).argmax(dim=-1)).item())
            measure_decode(model, kv_cache, first_token, sampler, decode_steps, seq_len)

        prefills = []
        decodes = []
        memories = []
        for _ in range(samples):
            logits, ttft, kv_cache, wall = measure_prefill(model, input_tensor)
            prefills.append(ttft * 1000)

            first_token = int(sampler.sample(logits).item())
            sec_per_step = measure_decode(model, kv_cache, first_token, sampler, decode_steps, seq_len)
            decodes.append(1.0 / sec_per_step)

            memories.append(measure_cache_memory(kv_cache))

        avg_prefill = sum(prefills) / len(prefills)
        avg_decode = sum(decodes) / len(decodes)
        avg_mem = sum(memories) / len(memories)

        result = {
            "model": model_name,
            "prompt": entry["name"],
            "seq_len": seq_len,
            "prefill_ttft_ms": f"{avg_prefill:.2f}",
            "decode_tok_per_sec": f"{avg_decode:.1f}",
            "cache_memory_mb": f"{avg_mem:.2f}",
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            **provenance,
        }
        results.append(result)
        status = (
            f"  {entry['name']:6s}  len={seq_len:<5d}  "
            f"prefill={avg_prefill:8.2f}ms  "
            f"decode={avg_decode:8.1f} tok/s  "
            f"cache={avg_mem:7.2f}MB"
        )
        print(status, file=sys.stderr)

    return results


def write_tsv(results: list[dict], file):
    if not results:
        return
    headers = list(results[0].keys())
    print("\t".join(headers), file=file)
    for r in results:
        print("\t".join(str(r[h]) for h in headers), file=file)


def _read_tsv(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _run_repo_benchmark(repo: pathlib.Path, out_path: pathlib.Path, opts: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        str(repo / "scripts" / "benchmark.py"),
        "--model",
        opts.model,
        "--warmup",
        str(opts.warmup),
        "--samples",
        str(opts.samples),
        "--decode-steps",
        str(opts.decode_steps),
        "--output",
        str(out_path),
    ]
    if opts.seq_lens:
        cmd += ["--seq-lens", *[str(x) for x in opts.seq_lens]]
    subprocess.run(cmd, check=True)


def run_ab(opts: argparse.Namespace) -> list[dict]:
    """Run base and candidate builds in alternating rounds and compare medians."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from bench_ab import compare_metric

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="snapmind-ab-"))
    refs = {"base": opts.base_ref, "candidate": opts.candidate_ref}
    worktrees: dict[str, pathlib.Path] = {}
    rounds: dict[str, list[pathlib.Path]] = {name: [] for name in refs}
    try:
        for name, ref in refs.items():
            wt = tmp_root / f"wt-{name}"
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt), ref],
                cwd=REPO_ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            worktrees[name] = wt

        for round_idx in range(opts.rounds):
            order = ["base", "candidate"] if round_idx % 2 == 0 else ["candidate", "base"]
            for name in order:
                out_path = tmp_root / f"{name}-r{round_idx}.tsv"
                print(f"[ab] round {round_idx + 1}/{opts.rounds}: {name}", file=sys.stderr)
                _run_repo_benchmark(worktrees[name], out_path, opts)
                rounds[name].append(out_path)

        # (prompt, metric) -> list of values per side
        values: dict[tuple[str, str], dict[str, list[float]]] = {}
        for name, paths in rounds.items():
            for path in paths:
                for row in _read_tsv(path):
                    for metric in AB_METRICS:
                        key = (row["prompt"], metric)
                        bucket = values.setdefault(key, {"base": [], "candidate": []})
                        bucket[name].append(float(row[metric]))

        results: list[dict] = []
        for (prompt, metric), bucket in sorted(values.items()):
            res = compare_metric(metric, bucket["base"], bucket["candidate"])
            results.append(
                {
                    "prompt": prompt,
                    "metric": metric,
                    "base_median": f"{res.base_median:.3f}",
                    "candidate_median": f"{res.candidate_median:.3f}",
                    "delta": f"{res.delta:+.3f}",
                    "noise": f"{res.noise:.3f}",
                    "verdict": "below noise" if res.below_noise else "difference",
                }
            )
        return results
    finally:
        for wt in worktrees.values():
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(wt)],
                cwd=REPO_ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)


def _main_ab(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="benchmark.py ab", description="Alternating-round A/B benchmark comparison")
    parser.add_argument("--base-ref", required=True, help="Git ref for the base build")
    parser.add_argument("--candidate-ref", required=True, help="Git ref for the candidate build")
    parser.add_argument("--rounds", type=int, default=3, help="Alternating rounds (odd count recommended)")
    parser.add_argument("--model", default="gpt2", choices=sorted(ARCHITECTURE.list()))
    parser.add_argument("--seq-lens", type=int, nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    opts = parser.parse_args(argv)

    rows = run_ab(opts)
    headers = ["prompt", "metric", "base_median", "candidate_median", "delta", "noise", "verdict"]
    if opts.output:
        out_path = pathlib.Path(opts.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            writer = csv.DictWriter(f, fieldnames=headers, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(f"Results written to {out_path}", file=sys.stderr)
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=headers, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "ab":
        _main_ab(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        description="KV cache benchmark runner (use 'benchmark.py ab ...' for A/B comparison)"
    )
    parser.add_argument("--model", default="gpt2", choices=sorted(ARCHITECTURE.list()))
    parser.add_argument("--seq-lens", type=int, nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--decode-steps", type=int, default=10)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    results = run_benchmark(
        model_name=args.model,
        seq_lens=args.seq_lens,
        warmup=args.warmup,
        samples=args.samples,
        decode_steps=args.decode_steps,
    )

    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            write_tsv(results, f)
        print(f"\nResults written to {out_path}", file=sys.stderr)
    else:
        write_tsv(results, sys.stdout)


if __name__ == "__main__":
    main()
