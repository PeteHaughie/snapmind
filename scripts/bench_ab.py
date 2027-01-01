#!/usr/bin/env python3
"""A/B comparison helpers for benchmark runs.

Both builds are measured on one host in alternating rounds.  Each metric is
summarised by its median over rounds.  Differences smaller than the noise bound
(max of any reported interval and the half-spread of either side) are reported
as "below noise", never as a difference.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class ABResult:
    metric: str
    base_median: float
    candidate_median: float
    delta: float
    noise: float
    below_noise: bool
    relative_delta: float | None


def _half_spread(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return (max(values) - min(values)) / 2.0


def compare_metric(
    metric: str,
    base_values: list[float],
    candidate_values: list[float],
    interval: float = 0.0,
) -> ABResult:
    """Compare medians and mark anything within the noise bound as below noise."""
    if not base_values or not candidate_values:
        raise ValueError("both base_values and candidate_values must be non-empty")
    base_median = statistics.median(base_values)
    candidate_median = statistics.median(candidate_values)
    delta = candidate_median - base_median
    noise = max(
        float(interval),
        _half_spread(base_values),
        _half_spread(candidate_values),
        0.0,
    )
    below_noise = abs(delta) <= noise
    relative = (delta / abs(base_median)) if base_median != 0 else None
    return ABResult(
        metric=metric,
        base_median=base_median,
        candidate_median=candidate_median,
        delta=delta,
        noise=noise,
        below_noise=below_noise,
        relative_delta=relative,
    )
