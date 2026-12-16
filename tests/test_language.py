"""Tests for caption-language selection, Hindi tokenising, and multilingual model selection."""
import pytest

import yt_qa.retrieval as rt
import yt_qa.transcript as tr
from yt_qa.answering import answer_question
from yt_qa.chunking import build_chunks
from yt_qa.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_MULTILINGUAL_MODEL, SAMPLE_TRANSCRIPTS_DIR
from yt_qa.pipeline import QAPipeline
from yt_qa.retrieval import HashingEmbedder, Retriever, latin_ratio, resolve_embedding_model, tokenize
from yt_qa.transcript import fetch_youtube_captions, load_transcript_file
from yt_qa.utils import is_english, language_label

HI_PATH = SAMPLE_TRANSCRIPTS_DIR / "gardening_hindi.json"


# ---------------------------------------------------------------- fake YouTube API objects
class FakeFetched:
    def to_raw_data(self):
        return [{"text": "hello world", "start": 0.0, "duration": 2.0}]


class FakeTrack:
    def __init__(self, code, generated=False):
        self.language_code, self.is_generated = code, generated
        self.language = code

    def fetch(self):
        return FakeFetched()


class FakeList:
    def __init__(self, tracks):
        self.tracks = tracks

    def __iter__(self):
        return iter(self.tracks)

    def find_transcript(self, langs):
        for lang in langs:  # exact match only, like the real library
            for t in self.tracks:
                if t.language_code == lang:
                    return t
        raise tr._yt_errors.NoTranscriptFound("abcdefghijk", langs, None)


def fetch_with(monkeypatch, tracks, langs=("en",)):
    class Api:
        def list(self, video_id):
            return FakeList(tracks)

    monkeypatch.setattr(tr, "YouTubeTranscriptApi", Api)
    return fetch_youtube_captions("abcdefghijk", langs)


# ---------------------------------------------------------------- Issue 1: English preference
def test_english_regional_variant_beats_hindi(monkeypatch):
    # Regression: the UI sends only ["en"]; 'en-US' must still be chosen over Hindi.
    result = fetch_with(monkeypatch, [FakeTrack("hi"), FakeTrack("en-US")], langs=["en"])
    assert result.language == "en-US" and not result.language_fallback


def test_exact_english_preferred_over_hindi(monkeypatch):
    result = fetch_with(monkeypatch, [FakeTrack("hi"), FakeTrack("en", generated=True)])
    assert result.language == "en" and result.is_generated is True
    assert any("auto-generated" in w for w in result.warnings)


def test_manual_english_variant_beats_generated_variant(monkeypatch):
    result = fetch_with(monkeypatch, [FakeTrack("en-GB", generated=True), FakeTrack("en-IN", generated=False)], ["en"])
    assert result.language == "en-IN"


def test_fallback_language_is_clearly_indicated(monkeypatch):
    result = fetch_with(monkeypatch, [FakeTrack("hi", generated=True), FakeTrack("hi-IN", generated=False)])
    assert result.language_fallback is True
    assert result.language == "hi-IN"  # manual preferred over generated
    assert any("No English captions" in w and "Hindi (hi-IN)" in w for w in result.warnings)


def test_no_tracks_is_not_found(monkeypatch):
    with pytest.raises(tr.TranscriptError) as e:
        fetch_with(monkeypatch, [])
    assert e.value.kind == "not_found"


def test_non_english_preference_is_respected(monkeypatch):
    result = fetch_with(monkeypatch, [FakeTrack("en"), FakeTrack("hi")], langs=["hi"])
    assert result.language == "hi" and not result.language_fallback


def test_language_helpers():
    assert is_english("en-GB") and is_english("en") and not is_english("hi") and not is_english(None)
    assert language_label("hi") == "Hindi (hi)"
    assert language_label("xx", "Klingon") == "Klingon (xx)"
    assert language_label(None) == "unknown language"


def test_old_transcript_files_without_new_fields_still_load():
    t = load_transcript_file(SAMPLE_TRANSCRIPTS_DIR / "gardening.json")
    assert t.language_fallback is False and t.language == "en"


# ---------------------------------------------------------------- Issue 2: Hindi + multilingual
def test_hindi_words_are_not_split():
    assert tokenize("गमले में छेद क्यों ज़रूरी हैं?") == ["गमले", "छेद", "ज़रूरी"]


def test_english_tokenising_unchanged():
    assert tokenize("How often should the plants be watering?") == ["often", "plant", "water"]


def test_latin_ratio():
    assert latin_ratio("hello") == 1.0
    assert latin_ratio("नमस्ते दुनिया") == 0.0
    assert latin_ratio("123 !!") == 1.0


def test_resolve_embedding_model():
    assert resolve_embedding_model("english") == DEFAULT_EMBEDDING_MODEL
    assert resolve_embedding_model("multilingual") == DEFAULT_MULTILINGUAL_MODEL
    assert resolve_embedding_model("auto", "en-US") == DEFAULT_EMBEDDING_MODEL
    assert resolve_embedding_model("auto", None) == DEFAULT_EMBEDDING_MODEL
    assert resolve_embedding_model("auto", "hi") == DEFAULT_MULTILINGUAL_MODEL
    assert resolve_embedding_model("my/custom-model") == "my/custom-model"


def test_hindi_query_finds_hindi_chunk_with_bm25():
    chunks = build_chunks(load_transcript_file(HI_PATH))
    hits = Retriever(chunks).search("गमले में छेद क्यों ज़रूरी हैं?", k=2, method="bm25")
    assert hits and any(h.chunk.start <= 30 < h.chunk.end for h in hits)


def test_english_query_vs_hindi_bm25_only_warns_and_refuses():
    chunks = build_chunks(load_transcript_file(HI_PATH))
    retriever = Retriever(chunks)  # no embedder -> BM25 only
    res = answer_question("Why does the pot need drainage holes?", retriever)
    assert res.status == "insufficient_evidence"  # no evidence is never turned into an answer
    assert any("cannot match an English question" in w for w in res.warnings)


def test_pipeline_auto_selects_multilingual_for_hindi(monkeypatch):
    marker = HashingEmbedder(dim=64)  # stand-in object so no model is downloaded
    monkeypatch.setitem(rt._EMBEDDER_CACHE, DEFAULT_MULTILINGUAL_MODEL, marker)
    pipe = QAPipeline(embedding_model="auto")
    pipe.load_file(HI_PATH)
    assert pipe.embedding_model_used == DEFAULT_MULTILINGUAL_MODEL
    assert pipe.retriever.embedder_name == marker.name and pipe.retriever.semantic_available


def test_pipeline_auto_selects_english_model_for_english(monkeypatch):
    marker = HashingEmbedder(dim=32)
    monkeypatch.setitem(rt._EMBEDDER_CACHE, DEFAULT_EMBEDDING_MODEL, marker)
    pipe = QAPipeline(embedding_model="auto")
    pipe.load_file(SAMPLE_TRANSCRIPTS_DIR / "gardening.json")
    assert pipe.embedding_model_used == DEFAULT_EMBEDDING_MODEL


def test_pipeline_manual_override_to_multilingual(monkeypatch):
    monkeypatch.setitem(rt._EMBEDDER_CACHE, DEFAULT_MULTILINGUAL_MODEL, HashingEmbedder(dim=32))
    pipe = QAPipeline(embedding_model="multilingual")
    pipe.load_file(SAMPLE_TRANSCRIPTS_DIR / "gardening.json")
    assert pipe.embedding_model_used == DEFAULT_MULTILINGUAL_MODEL


def test_multilingual_download_failure_degrades_with_clear_warning(monkeypatch):
    def boom(name):
        raise OSError("offline")

    monkeypatch.setattr(rt, "_EMBEDDER_CACHE", {})
    monkeypatch.setattr(rt, "SentenceTransformerEmbedder", boom)
    pipe = QAPipeline(embedding_model="multilingual")
    pipe.load_file(HI_PATH)
    assert not pipe.retriever.semantic_available
    assert any("BM25 only" in w and "non-English transcript" in w for w in pipe.warnings)


def test_custom_zero_arg_factory_still_works():
    pipe = QAPipeline(embedder_factory=HashingEmbedder)
    pipe.load_file(HI_PATH)
    assert pipe.embedding_model_used is None and pipe.retriever.semantic_available


def test_hindi_question_end_to_end_with_stand_in_embedder():
    pipe = QAPipeline(embedder_factory=HashingEmbedder)
    pipe.load_file(HI_PATH)
    res = pipe.ask("टमाटर को फ्रिज में क्यों नहीं रखना चाहिए?", method="hybrid", top_k=3)
    assert res.status == "passages"
    assert any(h.chunk.start <= 165 < h.chunk.end for h in res.hits)
    assert all(h.chunk.end > h.chunk.start for h in res.hits)  # timestamps preserved
