import json

import pytest

import yt_qa.transcript as tr
from yt_qa.pipeline import QAPipeline
from yt_qa.retrieval import HashingEmbedder
from yt_qa.transcript import TranscriptError, fetch_transcript, fetch_youtube_captions, load_transcript_file


class FakeApi:
    def __init__(self, exc):
        self.exc = exc

    def list(self, video_id):
        raise self.exc


def patch_api(monkeypatch, exc):
    monkeypatch.setattr(tr, "YouTubeTranscriptApi", lambda: FakeApi(exc))


def test_captions_disabled(monkeypatch):
    patch_api(monkeypatch, tr._yt_errors.TranscriptsDisabled("abcdefghijk"))
    with pytest.raises(TranscriptError) as e:
        fetch_youtube_captions("abcdefghijk")
    assert e.value.kind == "disabled"


def test_video_unavailable(monkeypatch):
    patch_api(monkeypatch, tr._yt_errors.VideoUnavailable("abcdefghijk"))
    with pytest.raises(TranscriptError) as e:
        fetch_youtube_captions("abcdefghijk")
    assert e.value.kind == "unavailable"


def test_ip_blocked(monkeypatch):
    patch_api(monkeypatch, tr._yt_errors.IpBlocked("abcdefghijk"))
    with pytest.raises(TranscriptError) as e:
        fetch_youtube_captions("abcdefghijk")
    assert e.value.kind == "blocked"


def test_network_error(monkeypatch):
    patch_api(monkeypatch, ConnectionError("offline"))
    with pytest.raises(TranscriptError) as e:
        fetch_youtube_captions("abcdefghijk")
    assert e.value.kind == "network"


def test_no_whisper_fallback_unless_enabled(monkeypatch):
    patch_api(monkeypatch, tr._yt_errors.TranscriptsDisabled("abcdefghijk"))
    called = []
    monkeypatch.setattr(tr, "fetch_whisper_transcript", lambda *a, **k: called.append(1))
    with pytest.raises(TranscriptError):
        fetch_transcript("abcdefghijk", allow_whisper_fallback=False)
    assert called == []


def test_whisper_fallback_used_when_enabled(monkeypatch, garden_transcript):
    patch_api(monkeypatch, tr._yt_errors.TranscriptsDisabled("abcdefghijk"))
    monkeypatch.setattr(tr, "fetch_whisper_transcript", lambda *a, **k: garden_transcript)
    result = fetch_transcript("abcdefghijk", allow_whisper_fallback=True)
    assert result.segments and "local transcription" in result.warnings[0]


def test_unavailable_video_never_falls_back(monkeypatch):
    patch_api(monkeypatch, tr._yt_errors.VideoUnavailable("abcdefghijk"))
    monkeypatch.setattr(tr, "fetch_whisper_transcript", lambda *a, **k: pytest.fail("should not be called"))
    with pytest.raises(TranscriptError):
        fetch_transcript("abcdefghijk", allow_whisper_fallback=True)


def test_load_file_errors(tmp_path):
    with pytest.raises(TranscriptError):
        load_transcript_file(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(TranscriptError):
        load_transcript_file(bad)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"video_id": "x", "segments": []}), encoding="utf-8")
    with pytest.raises(TranscriptError):
        load_transcript_file(empty)


def test_pipeline_invalid_url():
    with pytest.raises(TranscriptError) as e:
        QAPipeline(embedder_factory=None).load_url("hello world")
    assert e.value.kind == "invalid_url"
