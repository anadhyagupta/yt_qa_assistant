import pytest

from yt_qa.chunking import build_chunks
from yt_qa.config import SAMPLE_TRANSCRIPTS_DIR
from yt_qa.retrieval import HashingEmbedder, Retriever
from yt_qa.transcript import load_transcript_file


@pytest.fixture(scope="session")
def garden_transcript():
    return load_transcript_file(SAMPLE_TRANSCRIPTS_DIR / "gardening.json")


@pytest.fixture(scope="session")
def garden_chunks(garden_transcript):
    return build_chunks(garden_transcript)


@pytest.fixture(scope="session")
def garden_retriever(garden_chunks):
    # HashingEmbedder is a test-only stand-in; it avoids downloading a model.
    return Retriever(garden_chunks, embedder=HashingEmbedder())
