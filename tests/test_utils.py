import pytest

from yt_qa.utils import extract_video_id, format_timestamp, parse_timestamp, timestamp_url

VID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VID}",
        f"https://www.youtube.com/watch?v={VID}&t=42s&list=abc",
        f"youtube.com/watch?v={VID}",
        f"https://youtu.be/{VID}?si=xyz",
        f"https://m.youtube.com/watch?v={VID}",
        f"https://www.youtube.com/shorts/{VID}",
        f"https://www.youtube.com/embed/{VID}",
        f"https://www.youtube.com/live/{VID}",
        VID,
        f"  {VID}  ",
    ],
)
def test_extract_video_id_valid(url):
    assert extract_video_id(url) == VID


@pytest.mark.parametrize(
    "bad", ["", None, "not a url", "https://example.com/watch?v=" + VID, "https://www.youtube.com/", "https://youtu.be/short"]
)
def test_extract_video_id_invalid(bad):
    assert extract_video_id(bad) is None


def test_format_and_parse_timestamp():
    assert format_timestamp(0) == "0:00"
    assert format_timestamp(90) == "1:30"
    assert format_timestamp(3725) == "1:02:05"
    assert parse_timestamp("1:30") == 90
    assert parse_timestamp("1:02:05") == 3725
    assert parse_timestamp("abc") is None


def test_timestamp_url():
    assert timestamp_url(VID, 95.7) == f"https://www.youtube.com/watch?v={VID}&t=95s"
    assert timestamp_url("sample_video", 10) is None
