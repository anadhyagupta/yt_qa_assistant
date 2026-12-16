"""Transcript acquisition: YouTube captions first, faster-whisper fallback."""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .config import CACHE_DIR, DEFAULT_LANGUAGES
from .utils import is_english, language_label

try:  # youtube-transcript-api >= 1.0
    import youtube_transcript_api._errors as _yt_errors
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:  # pragma: no cover - handled at call time
    _yt_errors = None  # type: ignore[assignment]
    YouTubeTranscriptApi = None  # type: ignore[assignment,misc]


def _exc(*names: str) -> tuple[type[BaseException], ...]:
    if _yt_errors is None:
        return ()
    return tuple(c for c in (getattr(_yt_errors, n, None) for n in names) if c)


_DISABLED = _exc("TranscriptsDisabled")
_NOT_FOUND = _exc("NoTranscriptFound")
_UNAVAILABLE = _exc("VideoUnavailable", "VideoUnplayable", "InvalidVideoId", "AgeRestricted")
_BLOCKED = _exc("RequestBlocked", "IpBlocked", "PoTokenRequired")
_GENERIC = _exc("CouldNotRetrieveTranscript")


class TranscriptError(Exception):
    """Friendly, user-displayable transcript failure."""

    def __init__(self, message: str, kind: str = "unknown"):
        super().__init__(message)
        self.message = message
        self.kind = kind


@dataclass
class TranscriptSegment:
    text: str
    start: float
    duration: float = 0.0

    @property
    def end(self) -> float:
        return self.start + max(self.duration, 0.0)


@dataclass
class Transcript:
    video_id: str
    segments: list[TranscriptSegment]
    source: str  # "youtube_captions" | "whisper" | "sample_file"
    language: str | None = None
    title: str | None = None
    warnings: list[str] = field(default_factory=list)
    is_generated: bool | None = None  # True = auto-generated / ASR, False = human-made, None = unknown
    language_fallback: bool = False  # True if the preferred language was unavailable

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        segs = [
            TranscriptSegment(
                text=str(s["text"]),
                start=float(s["start"]),
                duration=float(s.get("duration", 0.0)),
            )
            for s in data.get("segments", [])
        ]
        return cls(
            video_id=str(data.get("video_id", "unknown")),
            segments=_clean_segments(segs),
            source=str(data.get("source", "sample_file")),
            language=data.get("language"),
            title=data.get("title"),
            warnings=list(data.get("warnings", [])),
            is_generated=data.get("is_generated"),
            language_fallback=bool(data.get("language_fallback", False)),
        )


def _clean_segments(segments: Iterable[TranscriptSegment]) -> list[TranscriptSegment]:
    cleaned = []
    for seg in segments:
        text = " ".join(seg.text.replace("\n", " ").split())
        if text:
            cleaned.append(TranscriptSegment(text=text, start=float(seg.start), duration=float(seg.duration)))
    cleaned.sort(key=lambda s: s.start)
    return cleaned


# --------------------------------------------------------------------------- files
def load_transcript_file(path: str | Path) -> Transcript:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TranscriptError(f"Transcript file not found: {path}", "not_found") from exc
    except json.JSONDecodeError as exc:
        raise TranscriptError(f"Transcript file is not valid JSON: {path} ({exc})", "unknown") from exc
    transcript = Transcript.from_dict(data)
    if not transcript.segments:
        raise TranscriptError(f"Transcript file has no usable segments: {path}", "not_found")
    return transcript


def save_transcript_file(transcript: Transcript, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- captions
def _select_transcript(transcript_list, langs: list[str]):
    """Pick a caption track. Returns (track | None, used_fallback_language).

    Order: exact preferred code -> same base language (en -> en-US/en-GB/en-IN),
    manual before auto-generated -> any other track (manual first) flagged as fallback.
    """
    available = list(transcript_list)
    try:
        return transcript_list.find_transcript(langs), False
    except _NOT_FOUND:
        pass
    for lang in langs:
        base = lang.split("-")[0].lower()
        matches = [t for t in available if t.language_code.split("-")[0].lower() == base]
        if matches:
            matches.sort(key=lambda t: bool(t.is_generated))  # stable: manual first
            return matches[0], False
    if not available:
        return None, False
    ordered = sorted(available, key=lambda t: bool(t.is_generated))
    return ordered[0], True


def fetch_youtube_captions(video_id: str, languages: Iterable[str] = DEFAULT_LANGUAGES) -> Transcript:
    """Fetch existing captions (manual or auto-generated) via youtube-transcript-api."""
    if YouTubeTranscriptApi is None:
        raise TranscriptError(
            "The 'youtube-transcript-api' package is not installed. Run: pip install -r requirements.txt",
            "missing_dependency",
        )
    langs = list(languages) or list(DEFAULT_LANGUAGES)
    warnings: list[str] = []
    chosen = None
    is_fallback = False
    raw: list[dict] = []
    language: str | None = None
    generated = False
    try:
        api = YouTubeTranscriptApi()
        transcript_list = api.list(video_id)
        chosen, is_fallback = _select_transcript(transcript_list, langs)
        if chosen is not None:
            raw = chosen.fetch().to_raw_data()
            language = chosen.language_code
            generated = bool(chosen.is_generated)
    except _DISABLED as exc:
        raise TranscriptError("Captions are disabled for this video.", "disabled") from exc
    except _NOT_FOUND as exc:
        raise TranscriptError("No captions were found for this video.", "not_found") from exc
    except _UNAVAILABLE as exc:
        raise TranscriptError(
            "This video is unavailable (private, removed, age-restricted, or region-locked).",
            "unavailable",
        ) from exc
    except _BLOCKED as exc:
        raise TranscriptError(
            "YouTube blocked the transcript request (often a cloud/VPN/shared IP or too many requests). "
            "Try again later or from a different network.",
            "blocked",
        ) from exc
    except _GENERIC as exc:
        raise TranscriptError("YouTube did not return a transcript for this video.", "not_found") from exc
    except Exception as exc:  # network errors, parsing changes, etc.
        raise TranscriptError(
            f"Could not fetch captions ({type(exc).__name__}). Check your internet connection and try again.",
            "network",
        ) from exc

    if chosen is None:
        raise TranscriptError("No captions were found for this video.", "not_found")

    label = language_label(language)
    kind = "auto-generated" if generated else "manually created"
    if is_fallback:
        wanted = "English" if all(is_english(x) for x in langs) else ", ".join(langs)
        warnings.append(
            f"No {wanted} captions are available. Using {label} captions ({kind}) instead. "
            "English questions need the multilingual embedding model to match them."
        )
    if generated:
        warnings.append("Captions are auto-generated and may contain recognition errors.")

    segments = _clean_segments(
        TranscriptSegment(text=r["text"], start=r["start"], duration=r.get("duration", 0.0)) for r in raw
    )
    if not segments:
        raise TranscriptError("The caption track was empty.", "not_found")
    return Transcript(
        video_id=video_id,
        segments=segments,
        source="youtube_captions",
        language=language,
        warnings=warnings,
        is_generated=generated,
        language_fallback=is_fallback,
    )


# --------------------------------------------------------------------------- whisper
def fetch_whisper_transcript(
    video_id: str,
    model_size: str = "base",
    max_minutes: float = 30.0,
    language: str | None = None,
    cache_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Transcript:
    """Download audio with yt-dlp and transcribe locally with faster-whisper (CPU).

    Only call this for videos you are permitted to download/transcribe.
    """
    note = progress or (lambda _msg: None)
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    cache_file = cache_dir / f"whisper_{video_id}_{model_size}.json"
    if cache_file.exists():
        try:
            cached = load_transcript_file(cache_file)
            cached.warnings = list(cached.warnings) + ["Loaded from local Whisper cache."]
            return cached
        except TranscriptError:
            pass  # fall through and re-create

    try:
        import yt_dlp
    except ImportError as exc:
        raise TranscriptError("'yt-dlp' is not installed (pip install yt-dlp).", "whisper_unavailable") from exc
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptError(
            "'faster-whisper' is not installed (pip install faster-whisper).", "whisper_unavailable"
        ) from exc

    url = f"https://www.youtube.com/watch?v={video_id}"
    has_ffmpeg = shutil.which("ffmpeg") is not None
    warnings: list[str] = []
    if not has_ffmpeg:
        warnings.append("FFmpeg not found on PATH; used the downloaded audio format directly (PyAV decoding).")

    with tempfile.TemporaryDirectory(prefix="ytqa_") as tmp:
        opts: dict = {
            "format": "bestaudio/best",
            "outtmpl": str(Path(tmp) / "%(id)s.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
        if has_ffmpeg:
            opts["postprocessors"] = [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}]
            opts["postprocessor_args"] = {"ffmpeg": ["-ar", "16000", "-ac", "1"]}
        try:
            note("Checking video length...")
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                duration = info.get("duration") if isinstance(info, dict) else None
                if duration and duration > max_minutes * 60:
                    raise TranscriptError(
                        f"Video is {duration / 60:.0f} min; the limit is {max_minutes:.0f} min. "
                        "Raise the limit in the sidebar if you really want this.",
                        "too_long",
                    )
                note("Downloading audio...")
                ydl.download([url])
        except TranscriptError:
            raise
        except Exception as exc:
            raise TranscriptError(
                "Audio download failed. The video may be private, age/region restricted, "
                f"live, or YouTube blocked the download ({type(exc).__name__}).",
                "download_blocked",
            ) from exc

        audio_files = [p for p in Path(tmp).glob(f"{video_id}.*") if p.suffix not in {".part", ".ytdl"}]
        if not audio_files:
            raise TranscriptError("Audio download finished but no audio file was found.", "download_blocked")
        audio_path = audio_files[0]

        try:
            note(f"Loading Whisper model '{model_size}' (first run downloads it)...")
            model = WhisperModel(model_size, device="cpu", compute_type="int8")
            note("Transcribing on CPU (this can take a while)...")
            seg_iter, info = model.transcribe(str(audio_path), language=language, vad_filter=True, beam_size=5)
            segments = _clean_segments(
                TranscriptSegment(text=s.text, start=s.start, duration=max(s.end - s.start, 0.0)) for s in seg_iter
            )
            detected = getattr(info, "language", None)
        except Exception as exc:
            raise TranscriptError(
                f"Local transcription failed ({type(exc).__name__}: {exc}).", "whisper_failed"
            ) from exc

    if not segments:
        raise TranscriptError("Whisper produced no text (silent or unsupported audio).", "whisper_failed")
    warnings.append(f"Transcript created locally with faster-whisper '{model_size}'; may contain errors.")
    result = Transcript(
        video_id=video_id,
        segments=segments,
        source="whisper",
        language=detected or language,
        warnings=warnings,
        is_generated=True,
    )
    try:
        save_transcript_file(result, cache_file)
    except OSError:
        pass
    return result


# --------------------------------------------------------------------------- orchestration
_FALLBACK_KINDS = {"disabled", "not_found", "blocked", "network"}


def fetch_transcript(
    video_id: str,
    languages: Iterable[str] = DEFAULT_LANGUAGES,
    allow_whisper_fallback: bool = False,
    whisper_model: str = "base",
    max_minutes: float = 30.0,
    progress: Callable[[str], None] | None = None,
) -> Transcript:
    """Captions first; optional local Whisper fallback when captions are unavailable."""
    try:
        return fetch_youtube_captions(video_id, languages)
    except TranscriptError as caption_error:
        if not allow_whisper_fallback or caption_error.kind not in _FALLBACK_KINDS:
            raise
        if progress:
            progress(f"{caption_error.message} Trying local transcription...")
        try:
            result = fetch_whisper_transcript(
                video_id, model_size=whisper_model, max_minutes=max_minutes, progress=progress
            )
        except TranscriptError as whisper_error:
            raise TranscriptError(
                f"{caption_error.message} Fallback transcription also failed: {whisper_error.message}",
                whisper_error.kind,
            ) from whisper_error
        result.warnings.insert(0, f"Captions unavailable ({caption_error.message}); used local transcription.")
        return result
