"""Reading video with FFmpeg: probing, frame extraction, browser copies and raw decoding.

A video is treated as a fixed grid of frames: frame N is the picture at N / fps seconds.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .errors import Cancelled, EngineError

Progress = Callable[[int, int], None]
ShouldCancel = Callable[[], bool]
FFMPEG = ["ffmpeg", "-y", "-nostdin", "-nostats", "-loglevel", "error"]
# FFmpeg's default conversion rounds down, which darkens the picture slightly.
ACCURATE = "flags=bicubic+accurate_rnd+full_chroma_int"
# FFmpeg's scale filter uses other names for two of the matrices that ffprobe reports.
SCALE_MATRIX = {"bt470bg": "bt470", "bt2020nc": "bt2020"}


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int  # as displayed, after any rotation flag
    height: int
    fps: Fraction
    duration: float
    has_audio: bool
    color_matrix: str  # matrix to assume when converting to RGB
    browser_ok: bool = True  # browsers can play it, with frames on the fixed grid

    @property
    def num_frames(self) -> int:
        return max(1, round(self.duration * self.fps))


@dataclass(frozen=True)
class Clip:
    """One section of a video. frames_dir holds its frames as JPEGs, if extracted."""

    info: VideoInfo
    first: int  # frame number in the source
    num_frames: int
    width: int  # tracking resolution
    height: int
    frames_dir: str = ""

    @property
    def start(self) -> float:
        return float(self.first / self.info.fps)

    def frame_path(self, index: int) -> Path:
        return Path(self.frames_dir) / f"{index:05d}.jpg"


def _fraction(text: str | None) -> Fraction:
    try:
        return Fraction(text or "0")
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _pick_fps(nominal: Fraction, average: Fraction) -> Fraction:
    """Use the nominal rate unless it is a container timebase, not a frame rate.

    Browser recordings, for example, often report 1000 fps.
    """
    if nominal <= 0:
        return average if average > 0 else Fraction(30)
    if nominal > 120 and nominal > average * 2:
        return min(average, Fraction(60)) if average > 0 else Fraction(30)
    return nominal


def _ffprobe(path: str, *args: str) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", *args, "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise EngineError("This file could not be read as a video.")
    return json.loads(result.stdout)


def _last_timestamp(path: str) -> float:
    """Length of a file whose header does not say, such as a browser recording."""
    packets = _ffprobe(path, "-select_streams", "v:0", "-show_entries", "packet=pts_time").get("packets", [])
    return max((float(p["pts_time"]) for p in packets if "pts_time" in p), default=0.0)


def probe(path: str | Path) -> VideoInfo:
    path = str(path)
    if not Path(path).is_file():
        raise EngineError(f"Video file not found: {path}")
    data = _ffprobe(path, "-show_streams", "-show_format")
    streams = data.get("streams", [])
    video = next(
        (s for s in streams if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise EngineError("This file has no video in it.")

    width, height = int(video["width"]), int(video["height"])
    rotation = next(
        (int(float(d["rotation"])) for d in video.get("side_data_list", []) if "rotation" in d), 0
    )
    if abs(rotation) % 180 == 90:
        width, height = height, width

    matrix = video.get("color_space", "unknown")
    if matrix not in ("bt709", "bt2020nc", "smpte170m", "bt470bg"):
        # Untagged video: players assume BT.709 for HD and BT.601 for SD.
        matrix = "bt709" if min(width, height) >= 720 else "smpte170m"

    nominal, average = _fraction(video.get("r_frame_rate")), _fraction(video.get("avg_frame_rate"))
    fps = _pick_fps(nominal, average)
    stated = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    audio = next((s.get("codec_name") for s in streams if s.get("codec_type") == "audio"), None)
    container = data.get("format", {}).get("format_name", "")
    video_codec, pixels = video.get("codec_name"), video.get("pix_fmt")
    playable = (
        "mp4" in container and video_codec in ("h264", "av1") and audio in (None, "aac", "mp3")
        or Path(path).suffix.lower() == ".webm" and video_codec in ("vp8", "vp9", "av1")
        and audio in (None, "opus", "vorbis")
    )
    late = float(video.get("start_time") or 0) - float(data["format"].get("start_time") or 0)
    steady = average > 0 and abs(average / fps - 1) < 0.005 and abs(late * fps) < 0.5
    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration=stated or _last_timestamp(path) + float(1 / fps),
        has_audio=audio is not None,
        color_matrix=matrix,
        browser_ok=bool(playable and steady and stated and pixels in ("yuv420p", "yuvj420p")),
    )


def tracking_size(info: VideoInfo, max_width: int = 1280) -> tuple[int, int]:
    """Size of extracted frames: no wider than max_width, with an even height."""
    if not max_width or info.width <= max_width:
        return info.width, round(info.height / 2) * 2
    return max_width, round(info.height * max_width / info.width / 2) * 2


def section_frames(info: VideoInfo, start: float, end: float | None) -> tuple[int, int]:
    """Turn times into a first frame and a frame count."""
    end = info.duration if end is None else min(end, info.duration)
    first, last = round(start * info.fps), round(end * info.fps)
    if first < 0 or last <= first:
        raise EngineError(f"Invalid section: {start:.2f}s to {end:.2f}s.")
    return first, last - first


def _grid_input(info: VideoInfo, first: int = 0) -> tuple[list[str], str]:
    """Input options and a filter that put a video on the frame grid, starting at a frame.

    Everything that reads frames goes through here, so frame N is the same picture
    everywhere. A source picture belongs to the grid frame nearest its timestamp, also
    when the video starts late or its frames are unevenly spaced.
    """
    if not first:
        return ["-i", info.path], f"fps={info.fps}:start_time=0"
    # Half a frame early is the earliest timestamp that still belongs to this frame.
    seek = float((first - Fraction(1, 2)) / info.fps)
    shift = f"setpts=PTS-{float(1 / info.fps / 2):.9f}/TB"
    return ["-ss", f"{seek:.6f}", "-i", info.path], f"{shift},fps={info.fps}:start_time=0"


def run_ffmpeg(
    args: list[str],
    action: str,
    total: int = 0,
    on_progress: Progress | None = None,
    should_cancel: ShouldCancel | None = None,
) -> None:
    """Run FFmpeg to completion, reporting frames done and stopping on request."""
    cmd = FFMPEG + ["-progress", "pipe:1", "-stats_period", "0.2"] + args
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True)
        try:
            if should_cancel and should_cancel():
                raise Cancelled()
            for line in proc.stdout:
                if should_cancel and should_cancel():
                    raise Cancelled()
                if on_progress and line.startswith("frame="):
                    on_progress(min(int(line[6:]), total), total)
            proc.wait()
        finally:
            stop_process(proc)
            proc.stdout.close()
        check_exit(proc, errors, action)


def extract_frames(
    info: VideoInfo,
    out_dir: str | Path,
    start: float = 0.0,
    end: float | None = None,
    max_width: int = 1280,
    on_progress: Progress | None = None,
    should_cancel: ShouldCancel | None = None,
) -> Clip:
    """Write the section as 00000.jpg, 00001.jpg, ... no wider than max_width (0 = original)."""
    first, count = section_frames(info, start, end)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.jpg")):
        raise EngineError(f"Frame folder is not empty: {out}")
    width, height = tracking_size(info, max_width)
    source, grid = _grid_input(info, first)
    run_ffmpeg(
        source + ["-map", "0:v:0", "-frames:v", str(count), "-vf", f"{grid},scale={width}:{height}",
                  "-q:v", "2", "-start_number", "0", str(out / "%05d.jpg")],
        "extract frames", count, on_progress, should_cancel,
    )
    return open_clip(info, out, first)


def open_clip(info: VideoInfo, frames_dir: str | Path, first: int) -> Clip:
    """Reopen frames written earlier by extract_frames."""
    count = sum(1 for _ in Path(frames_dir).glob("*.jpg"))
    if count == 0:
        raise EngineError("There are no frames in this section.")
    image = cv2.imread(str(Path(frames_dir) / "00000.jpg"))
    if image is None:
        raise EngineError(f"Could not read the first frame in {frames_dir}")
    height, width = image.shape[:2]
    return Clip(info, first, count, width, height, str(frames_dir))


def make_proxy(
    info: VideoInfo,
    output: str | Path,
    on_progress: Progress | None = None,
    should_cancel: ShouldCancel | None = None,
) -> None:
    """Write a copy any browser can play and seek quickly. Exports never use it."""
    output = Path(output)
    partial = output.with_name(f"{output.stem}.part.mp4")
    width, height = tracking_size(info, 1920)
    source, grid = _grid_input(info)
    try:
        run_ffmpeg(
            source + ["-map", "0:v:0", "-map", "0:a:0?",
             "-vf", f"{grid},scale={width // 2 * 2}:{height}", "-pix_fmt", "yuv420p",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-g", str(max(1, round(info.fps))),
             "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-movflags", "+faststart", str(partial)],
            "convert this video for the browser", info.num_frames, on_progress, should_cancel,
        )
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)


def read_frames(
    info: VideoInfo, first: int = 0, count: int | None = None, size: tuple[int, int] | None = None
) -> Iterator[np.ndarray]:
    """Decode frames as read-only BGR arrays, at the source size unless given another."""
    width, height = size or (info.width, info.height)
    source, grid = _grid_input(info, first)
    matrix = SCALE_MATRIX.get(info.color_matrix, info.color_matrix)
    scale = f"scale={width}:{height}:in_color_matrix={matrix}:{ACCURATE}"
    cmd = FFMPEG + source + [
        "-map", "0:v:0", "-frames:v", str(count or info.num_frames), "-vf", f"{grid},{scale}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    length = width * height * 3
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=length)
        try:
            while len(data := proc.stdout.read(length)) == length:
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
            proc.wait()
            check_exit(proc, errors, "decode the video")
        finally:
            proc.stdout.close()
            stop_process(proc)


def stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait()


def check_exit(proc: subprocess.Popen, errors, action: str) -> None:
    if proc.returncode != 0:
        errors.seek(0)
        detail = errors.read().decode("utf-8", "replace").strip()[-800:]
        raise EngineError(f"FFmpeg could not {action}: {detail or proc.returncode}")
