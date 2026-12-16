from yt_qa.chunking import build_chunks
from yt_qa.config import ChunkConfig
from yt_qa.transcript import TranscriptSegment


def segs(n=10, dur=15):
    return [TranscriptSegment(text=f"segment number {i} text", start=i * dur, duration=dur) for i in range(n)]


def test_chunks_preserve_timestamps_and_cover_everything():
    chunks = build_chunks(segs(), video_id="v", config=ChunkConfig(max_seconds=45, max_words=100, overlap_segments=1))
    assert chunks[0].start == 0
    assert chunks[-1].end == 150
    for c in chunks:
        assert c.end > c.start
        assert c.end - c.start <= 45 + 1e-9
    covered = set()
    for c in chunks:
        for i in range(10):
            if c.start <= i * 15 < c.end:
                covered.add(i)
    assert covered == set(range(10))


def test_overlap_zero_has_no_shared_segments():
    chunks = build_chunks(segs(), video_id="v", config=ChunkConfig(max_seconds=30, max_words=100, overlap_segments=0))
    for a, b in zip(chunks, chunks[1:]):
        assert b.start >= a.end - 1e-9


def test_always_progresses_with_huge_overlap():
    chunks = build_chunks(segs(), video_id="v", config=ChunkConfig(max_seconds=30, max_words=100, overlap_segments=99))
    assert 1 < len(chunks) <= 10


def test_empty_and_blank_segments():
    assert build_chunks([], video_id="v") == []
    assert build_chunks([TranscriptSegment("   ", 0, 5)], video_id="v") == []


def test_single_long_segment_is_kept():
    c = build_chunks([TranscriptSegment("word " * 500, 0, 600)], video_id="v")
    assert len(c) == 1 and c[0].start == 0
