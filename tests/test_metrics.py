import pytest

from yt_qa.metrics import first_relevant_rank, hit_at_k, recall_at_k, reciprocal_rank_at_k

RANKED = [(0, 45), (30, 75), (90, 135)]  # chunk (start, end) in rank order


def test_hit_and_rank():
    spans = [(100, 110)]
    assert first_relevant_rank(RANKED, spans) == 3
    assert hit_at_k(RANKED, spans, 2) == 0.0
    assert hit_at_k(RANKED, spans, 3) == 1.0
    assert reciprocal_rank_at_k(RANKED, spans, 3) == pytest.approx(1 / 3)
    assert reciprocal_rank_at_k(RANKED, spans, 2) == 0.0


def test_recall_multi_span():
    spans = [(10, 20), (60, 70), (200, 210)]
    assert recall_at_k(RANKED, spans, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, spans, 2) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, spans, 3) == pytest.approx(2 / 3)


def test_boundaries_are_exclusive():
    assert hit_at_k([(0, 15)], [(15, 30)], 1) == 0.0
    assert hit_at_k([(0, 16)], [(15, 30)], 1) == 1.0


def test_empty_spans():
    assert recall_at_k(RANKED, [], 3) == 0.0
    assert first_relevant_rank([], [(0, 1)]) is None
