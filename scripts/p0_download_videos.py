"""Download the source videos listed in data/segments.csv.

Raw videos are stored locally in data/raw_videos/ and are never committed
(see .gitignore). Only video IDs and time ranges are kept in the repository.
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pytubefix import YouTube

ROOT = Path(__file__).resolve().parent.parent
SEGMENTS_CSV = ROOT / "data" / "segments.csv"
VIDEO_DIR = ROOT / "data" / "raw_videos"


def download(video_id):
    path = VIDEO_DIR / f"{video_id}.mp4"
    if path.exists():
        return video_id, "exists"
    try:
        yt = YouTube(f"https://www.youtube.com/watch?v={video_id}")
        stream = (
            yt.streams.filter(progressive=True, file_extension="mp4")
            .order_by("resolution").desc().first()
        )
        if stream is None:
            stream = (
                yt.streams.filter(file_extension="mp4", only_video=True)
                .order_by("resolution").desc().first()
            )
        stream.download(output_path=str(VIDEO_DIR), filename=f"{video_id}.mp4")
        return video_id, f"downloaded ({stream.resolution})"
    except Exception as e:  # network / availability errors
        return video_id, f"FAILED: {e}"


def main():
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    with open(SEGMENTS_CSV, newline="", encoding="utf-8") as f:
        ids = sorted({row["video_id"] for row in csv.DictReader(f)})
    print(f"{len(ids)} videos in {SEGMENTS_CSV.name}")

    failed = 0
    with ThreadPoolExecutor(6) as pool:
        for vid, status in pool.map(download, ids):
            print(f"  {vid}: {status}")
            failed += status.startswith("FAILED")
    if failed:
        sys.exit(f"{failed} downloads failed")


if __name__ == "__main__":
    main()
