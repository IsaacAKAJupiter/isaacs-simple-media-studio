"""Compositing masks onto the source and encoding the result."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .errors import Cancelled, EngineError
from .masks import MaskTrack, RefineSettings, ShapeTrack, refine
from .media import (
    ACCURATE, FFMPEG, Clip, ShouldCancel, check_exit, read_frames, run_ffmpeg, stop_process,
)


TRANSPARENT = (".png", ".webp", ".gif")  # formats that can have a transparent background
STILL = (".png", ".jpg", ".webp")


@dataclass(frozen=True)
class ExportSettings:
    refine: RefineSettings = field(default_factory=RefineSettings)
    bg_opacity: float = 1.0  # 1 = black background, 0 = untouched
    transparent: bool = False  # cut the background out instead of darkening it
    crf: int = 18
    preset: str = "fast"


def output_size(
    clip: Clip, boxes: np.ndarray | None, size: tuple[int, int] | None, suffix: str
) -> tuple[int, int]:
    """Size an export will have: as asked, else the largest crop, else the source size.

    boxes are in tracking pixels, as for export_clip.
    """
    info = clip.info
    if size is None and boxes is None:
        size = info.width, info.height
    elif size is None:
        largest = np.asarray(boxes, float)[:, 2:].max(axis=0)
        size = largest[0] * info.width / clip.width, largest[1] * info.height / clip.height
    step = 2 if suffix == ".mp4" else 1  # H.264 needs even sizes
    return tuple(max(2, round(v) // step * step) for v in size)


def export_clip(
    clip: Clip,
    track: MaskTrack | ShapeTrack | None,
    output: str | Path,
    settings: ExportSettings = ExportSettings(),
    boxes: np.ndarray | None = None,
    size: tuple[int, int] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: ShouldCancel | None = None,
) -> tuple[int, int]:
    """Write the isolated clip and return its size. The file name decides the format.

    .mp4 keeps the audio; .gif and .webp loop; .png, .jpg and one-frame .webp are stills.
    Without a track the background is left alone. boxes (in tracking pixels, see crop.py)
    crops each frame. size sets the output size, which otherwise fits the largest crop.
    """
    info, output = clip.info, Path(output)
    suffix = output.suffix.lower()
    if settings.transparent and suffix not in TRANSPARENT:
        raise EngineError(f"{suffix[1:].upper()} files cannot have a transparent background.")
    if track is not None and (len(track), track.width, track.height) != (
        clip.num_frames, clip.width, clip.height
    ):
        raise EngineError("These masks belong to a different clip.")
    if boxes is not None and len(boxes) != clip.num_frames:
        raise EngineError("There must be one crop box per frame.")
    out_size = output_size(clip, boxes, size, suffix)
    if boxes is None:
        boxes = np.tile([0.0, 0.0, info.width, info.height], (clip.num_frames, 1))
    else:
        boxes = np.asarray(boxes, float) * np.tile([info.width / clip.width, info.height / clip.height], 2)

    def composed() -> Iterator[np.ndarray]:
        frames = read_frames(info, clip.first, clip.num_frames)
        done = 0
        try:
            for index, frame in zip(range(clip.num_frames), frames):
                if should_cancel and should_cancel():
                    raise Cancelled()
                mask = None if track is None else track[index]
                yield _compose(frame, mask, boxes[index], out_size, settings)
                done += 1
                if on_progress:
                    on_progress(done, clip.num_frames)
        finally:
            frames.close()
        if done != clip.num_frames:
            raise EngineError(f"Only {done} of {clip.num_frames} frames could be decoded.")

    partial = output.with_name(f"{output.stem}.part{suffix}")
    pictures = composed()
    try:
        if suffix in STILL and clip.num_frames == 1:
            _write_still(next(pictures), partial)
        elif suffix == ".gif":
            _write_gif(pictures, clip, out_size, settings, partial, should_cancel)
        elif suffix in (".mp4", ".webp"):
            encoder = _mp4_options(clip, settings) if suffix == ".mp4" else [
                "-c:v", "libwebp_anim", "-quality", "85", "-loop", "0", "-an",
            ]
            _encode(pictures, clip, out_size, settings, encoder, partial)
        else:
            raise EngineError(f"A moving picture cannot be saved as {suffix[1:].upper()}.")
        os.replace(partial, output)
    finally:
        pictures.close()
        partial.unlink(missing_ok=True)
    return out_size


def _compose(frame, mask, box, out_size, settings: ExportSettings) -> np.ndarray:
    """One finished frame: BGR, or BGRA with a transparent background."""
    height, width = frame.shape[:2]
    cropped = tuple(box) != (0, 0, *out_size)
    alpha = None
    if mask is not None:
        alpha = refine(mask, settings.refine)
        keep = 0 if settings.transparent else 255 * (1 - min(1.0, max(0.0, settings.bg_opacity)))
        if keep:
            alpha = np.rint(keep + alpha * ((255 - keep) / 255)).astype(np.uint8)
        if alpha.shape != (height, width):
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
    elif settings.transparent:
        alpha = np.full((height, width), 255, np.uint8)
    if cropped:
        frame = _crop(frame, box, *out_size)
        alpha = None if alpha is None else _crop(alpha, box, *out_size)
    if alpha is None:
        return frame
    if not settings.transparent:
        return cv2.multiply(frame, cv2.merge((alpha, alpha, alpha)), scale=1 / 255)
    # Remove the hidden background, except next to the edge: lossy formats blend colours there.
    near = cv2.dilate(alpha, np.ones((17, 17), np.uint8))
    result = cv2.merge((*cv2.split(frame), alpha))
    result[near == 0] = 0
    return result


def _crop(image: np.ndarray, box, out_w: int, out_h: int) -> np.ndarray:
    """Fit a box into the output at sub-pixel position, so slow moves do not judder."""
    x, y, w, h = box
    fit = min(out_w / w, out_h / h)
    if fit < 0.6:
        # Average neighbouring pixels first; plain sampling would shimmer.
        small = cv2.resize(image, None, fx=fit, fy=fit, interpolation=cv2.INTER_AREA)
        rx, ry = small.shape[1] / image.shape[1], small.shape[0] / image.shape[0]
        return _crop(small, (x * rx, y * ry, w * rx, h * ry), out_w, out_h)
    left, top = (out_w - w * fit) / 2, (out_h - h * fit) / 2
    half = fit / 2 - 0.5  # OpenCV puts pixel centres on whole numbers
    matrix = np.array([[fit, 0, left - x * fit + half], [0, fit, top - y * fit + half]])
    result = cv2.warpAffine(
        image, matrix, (out_w, out_h),
        flags=cv2.INTER_CUBIC if fit > 1.2 else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Black bars where the box shape does not match the output shape.
    bar_x, bar_y = round(left), round(top)
    if bar_x > 0:
        result[:, :bar_x] = 0
        result[:, out_w - bar_x:] = 0
    if bar_y > 0:
        result[:bar_y] = 0
        result[out_h - bar_y:] = 0
    return result


def _write_still(picture: np.ndarray, output: Path) -> None:
    options = {".jpg": [cv2.IMWRITE_JPEG_QUALITY, 95], ".webp": [cv2.IMWRITE_WEBP_QUALITY, 95]}
    ok, data = cv2.imencode(output.suffix, picture, options.get(output.suffix, []))
    if not ok:
        raise EngineError("The image could not be saved.")
    output.write_bytes(data.tobytes())


def _encode(
    pictures: Iterator[np.ndarray], clip: Clip, size: tuple[int, int], settings: ExportSettings,
    encoder: list[str], output: Path,
) -> None:
    cmd = FFMPEG + [
        "-f", "rawvideo", "-pix_fmt", "bgra" if settings.transparent else "bgr24",
        "-s", f"{size[0]}x{size[1]}", "-r", str(clip.info.fps), "-i", "-", *encoder, str(output),
    ]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            for picture in pictures:
                try:
                    proc.stdin.write(picture.tobytes())
                except OSError:
                    break  # FFmpeg stopped early; check_exit reports why
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait()
            check_exit(proc, errors, "save the result")
        finally:
            stop_process(proc)


def _write_gif(pictures, clip: Clip, size, settings: ExportSettings, output: Path, should_cancel) -> None:
    """Pick the best 256 colours for the whole clip first, then draw it with them."""
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="gif.part.") as temp:
        frames, palette = str(Path(temp) / "frames.mkv"), str(Path(temp) / "palette.png")
        _encode(pictures, clip, size, settings, ["-c:v", "ffv1"], Path(frames))
        rate = f"fps={min(clip.info.fps, 50)}"  # browsers slow down anything faster
        clear = int(settings.transparent)
        run_ffmpeg(
            ["-i", frames, "-vf", f"{rate},palettegen=reserve_transparent={clear}", palette],
            "choose the GIF's colours", should_cancel=should_cancel,
        )
        run_ffmpeg(
            ["-i", frames, "-i", palette, "-lavfi",
             f"{rate}[v];[v][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle", "-loop", "0", str(output)],
            "save the GIF", should_cancel=should_cancel,
        )


def _mp4_options(clip: Clip, settings: ExportSettings) -> list[str]:
    info = clip.info
    audio = []
    if info.has_audio:
        seek = ["-ss", f"{clip.start:.3f}"] if clip.first else []
        audio = seek + ["-i", info.path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
    return audio + [
        # Without this, FFmpeg writes untagged BT.601, which players show with shifted colours in HD.
        "-vf", f"scale=out_color_matrix=bt709:out_range=tv:{ACCURATE}",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:v", "libx264", "-crf", str(settings.crf), "-preset", settings.preset, "-pix_fmt", "yuv420p",
        "-t", f"{float(clip.num_frames / info.fps):.6f}", "-movflags", "+faststart",
    ]
