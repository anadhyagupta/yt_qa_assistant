"""Turn timestamped transcript segments into timestamped chunks."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import ChunkConfig
from .transcript import Transcript, TranscriptSegment


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    video_id: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_chunks(
    transcript: Transcript | list[TranscriptSegment],
    video_id: str | None = None,
    config: ChunkConfig = ChunkConfig(),
) -> list[Chunk]:
    """Greedy windowing over segments with optional segment overlap.

    Every chunk keeps the start/end time of the first/last segment it contains.
    """
    if isinstance(transcript, Transcript):
        segs = transcript.segments
        vid = video_id or transcript.video_id
    else:
        segs = transcript
        vid = video_id or "unknown"
    segs = [s for s in segs if s.text.strip()]
    n = len(segs)
    chunks: list[Chunk] = []
    i = 0
    while i < n:
        j = i
        words = 0
        while j < n:
            w = len(segs[j].text.split())
            if j > i and (words + w > config.max_words or segs[j].end - segs[i].start > config.max_seconds):
                break
            words += w
            j += 1
        window = segs[i:j]
        end = window[-1].end
        if end <= window[-1].start and j < n:  # zero-duration segment: use next start
            end = segs[j].start
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                video_id=vid,
                start=window[0].start,
                end=max(end, window[0].start),
                text=" ".join(s.text for s in window),
            )
        )
        if j >= n:
            break
        i = max(j - config.overlap_segments, i + 1)
    return chunks
