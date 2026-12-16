import pytest

from yt_qa.retrieval import (
    HashingEmbedder,
    Retriever,
    RetrievalUnavailable,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("How often should the plants be watering?") == ["often", "plant", "water"]


def test_rrf_math():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    order = [d for d, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)]
    assert order[0] == 1  # 1/61+1/62 beats 3's 1/63+1/61


def test_rrf_empty():
    assert reciprocal_rank_fusion([[], []]) == []


def test_bm25_finds_drainage_chunk(garden_retriever):
    hits = garden_retriever.search("why drainage holes in the pot", k=3, method="bm25")
    assert hits and hits[0].method == "bm25"
    assert any(h.chunk.start <= 30 < h.chunk.end or h.chunk.start <= 44 < h.chunk.end for h in hits[:2])
    assert all(h.chunk.end > h.chunk.start for h in hits)


@pytest.mark.parametrize("method", ["bm25", "semantic", "hybrid"])
def test_all_methods_return_ranked_hits(garden_retriever, method):
    hits = garden_retriever.search("fertilizer potassium flowers", k=4, method=method)
    assert 1 <= len(hits) <= 4
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert any("potassium" in h.chunk.text for h in hits[:2])


def test_hybrid_scores_are_rrf(garden_retriever):
    hits = garden_retriever.search("tomato blossom end rot calcium", k=3, method="hybrid")
    assert hits[0].score <= 2 / 61 + 1e-9
    assert hits[0].bm25_rank is not None and hits[0].semantic_rank is not None


def test_no_overlap_query_returns_no_bm25_hits(garden_retriever):
    assert garden_retriever.search("zzzz qqqq", k=3, method="bm25") == []


def test_degrades_without_embedder(garden_chunks):
    r = Retriever(garden_chunks, embedder=None)
    assert not r.semantic_available
    hits = r.search("watering schedule", k=3, method="hybrid")
    assert hits and hits[0].method == "bm25"
    with pytest.raises(RetrievalUnavailable):
        r.search("watering schedule", k=3, method="semantic")


def test_broken_embedder_is_handled(garden_chunks):
    class Broken(HashingEmbedder):
        def encode(self, texts):
            raise RuntimeError("model exploded")

    r = Retriever(garden_chunks, embedder=Broken())
    assert not r.semantic_available and "model exploded" in r.semantic_error
    assert r.search("pot size", k=2, method="hybrid")


def test_invalid_method_and_empty_inputs(garden_retriever, garden_chunks):
    with pytest.raises(ValueError):
        garden_retriever.search("x", method="nope")
    assert garden_retriever.search("   ", k=3) == []
    with pytest.raises(ValueError):
        Retriever([], embedder=None)
