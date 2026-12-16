"""Retrieval metrics on time-span ground truth: Hit@k, Recall@k, MRR@k.

Ground truth = list of relevant time spans (start, end) in seconds. A retrieved
chunk is relevant if its [start, end) interval overlaps a span. Using time spans
(not chunk IDs) keeps the metrics valid across different chunking settings.

Definitions (per question, then averaged over answerable questions):
  Hit@k    = 1 if any of the top-k chunks overlaps any relevant span, else 0
  Recall@k = (relevant spans overlapped by >=1 top-k chunk) / (total relevant spans)
  MRR@k    = 1 / rank of the first relevant chunk if it is within top-k, else 0
"""
from __future__ import annotations

from typing import Sequence

Span = tuple[float, float]


def overlaps(chunk_start: float, chunk_end: float, span: Span) -> bool:
    return chunk_start < span[1] and chunk_end > span[0]


def _relevant_flags(ranked: Sequence[tuple[float, float]], spans: Sequence[Span]) -> list[bool]:
    return [any(overlaps(s, e, sp) for sp in spans) for s, e in ranked]


def first_relevant_rank(ranked: Sequence[tuple[float, float]], spans: Sequence[Span]) -> int | None:
    for pos, flag in enumerate(_relevant_flags(ranked, spans), start=1):
        if flag:
            return pos
    return None


def hit_at_k(ranked: Sequence[tuple[float, float]], spans: Sequence[Span], k: int) -> float:
    return 1.0 if any(_relevant_flags(ranked[:k], spans)) else 0.0


def recall_at_k(ranked: Sequence[tuple[float, float]], spans: Sequence[Span], k: int) -> float:
    if not spans:
        return 0.0
    top = ranked[:k]
    covered = sum(1 for sp in spans if any(overlaps(s, e, sp) for s, e in top))
    return covered / len(spans)


def reciprocal_rank_at_k(ranked: Sequence[tuple[float, float]], spans: Sequence[Span], k: int) -> float:
    rank = first_relevant_rank(ranked[:k], spans)
    return 1.0 / rank if rank else 0.0


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
