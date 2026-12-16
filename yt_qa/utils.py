"""URL parsing and timestamp helpers."""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_TS_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})$")

_YT_HOSTS = {
    "youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
}


LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
    "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi", "ur": "Urdu",
    "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
    "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "ar": "Arabic",
}


def is_english(language_code: str | None) -> bool:
    """True for 'en', 'en-US', 'en-GB', 'en-IN', ..."""
    return bool(language_code) and language_code.split("-")[0].lower() == "en"


def language_label(language_code: str | None, fallback_name: str | None = None) -> str:
    """'hi' -> 'Hindi (hi)'. Unknown codes fall back to the supplied name or the raw code."""
    if not language_code:
        return fallback_name or "unknown language"
    base = language_code.split("-")[0].lower()
    return f"{LANGUAGE_NAMES.get(base) or fallback_name or language_code} ({language_code})"


def is_valid_video_id(value: str | None) -> bool:
    return bool(value) and bool(_VIDEO_ID_RE.match(value or ""))


def extract_video_id(url_or_id: str | None) -> str | None:
    """Return the 11-character video ID from a YouTube URL (or a bare ID)."""
    if not url_or_id:
        return None
    text = url_or_id.strip()
    if is_valid_video_id(text):
        return text
    if "://" not in text:
        text = "https://" + text
    try:
        parsed = urlparse(text)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    candidate: str | None = None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in _YT_HOSTS:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
                candidate = parts[1]
    return candidate if is_valid_video_id(candidate) else None


def format_timestamp(seconds: float) -> str:
    """90 -> '1:30', 3725 -> '1:02:05'."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def parse_timestamp(text: str) -> float | None:
    """'1:30' -> 90.0, '1:02:05' -> 3725.0. Returns None if malformed."""
    match = _TS_RE.match(text.strip())
    if not match:
        return None
    hours = int(match.group(1) or 0)
    return float(hours * 3600 + int(match.group(2)) * 60 + int(match.group(3)))


def watch_url(video_id: str) -> str | None:
    if not is_valid_video_id(video_id):
        return None
    return f"https://www.youtube.com/watch?v={video_id}"


def timestamp_url(video_id: str, seconds: float) -> str | None:
    """Clickable link that opens the video at the given second."""
    base = watch_url(video_id)
    if base is None:
        return None
    return f"{base}&t={max(0, int(seconds))}s"
