"""Episode results and the metrics the evaluation reports (net cost includes compile cost)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

HIT_PATHS = frozenset({"cache", "compiled", "replay"})


@dataclass(frozen=True)
class EpisodeResult:
    request: str
    answer: str
    tokens: int
    compile_tokens: int
    seconds: float
    path: str
    success: bool


def cumulative_net_tokens(results: Sequence[EpisodeResult]) -> list[int]:
    total, curve = 0, []
    for result in results:
        total += result.tokens + result.compile_tokens
        curve.append(total)
    return curve


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    rank = math.ceil(q * len(sorted_values))  # nearest-rank method
    return sorted_values[max(rank, 1) - 1]


def summarize(results: Sequence[EpisodeResult]) -> dict[str, float]:
    n = len(results)
    seconds = sorted(r.seconds for r in results)
    return {
        "episodes": n,
        "success_rate": sum(r.success for r in results) / n if n else 0.0,
        "hit_rate": sum(r.path in HIT_PATHS for r in results) / n if n else 0.0,
        "fallback_rate": sum(r.path == "fallback" for r in results) / n if n else 0.0,
        "net_tokens": sum(r.tokens + r.compile_tokens for r in results),
        "p50_seconds": _percentile(seconds, 0.50),
        "p95_seconds": _percentile(seconds, 0.95),
    }
