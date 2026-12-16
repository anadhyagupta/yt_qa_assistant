from yt_qa.config import SAMPLE_TRANSCRIPTS_DIR
from yt_qa.pipeline import QAPipeline
from yt_qa.retrieval import HashingEmbedder


def test_offline_end_to_end_without_ollama():
    pipe = QAPipeline(embedder_factory=HashingEmbedder)
    pipe.load_file(SAMPLE_TRANSCRIPTS_DIR / "python_basics.json")
    res = pipe.ask("How do I loop over keys and values in a dictionary?", method="hybrid", top_k=3)
    assert res.status == "passages"
    assert any("items method" in h.chunk.text for h in res.hits)


def test_pipeline_survives_embedder_failure():
    def boom():
        raise OSError("no internet, cannot download model")

    pipe = QAPipeline(embedder_factory=boom)
    pipe.load_file(SAMPLE_TRANSCRIPTS_DIR / "python_basics.json")
    assert any("BM25 only" in w for w in pipe.warnings)
    res = pipe.ask("What is a list comprehension?", method="semantic")
    assert res.status == "passages" and res.method_used == "bm25"
    assert any("BM25" in w for w in res.warnings)


def test_ask_before_load_raises():
    import pytest

    with pytest.raises(RuntimeError):
        QAPipeline(embedder_factory=None).ask("hi")
