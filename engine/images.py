"""Images and animations: turned into files the rest of the engine reads like any video.

FFmpeg cannot read animated WebP and ignores photo rotation and colour profiles, so Pillow
does the reading here. A still image becomes a one-frame PNG. An animation becomes a lossless
video at a steady frame rate.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
import warnings
from fractions import Fraction
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .errors import EngineError
from .media import FFMPEG, check_exit, stop_process

FORMATS = ["PNG", "JPEG", "WEBP", "GIF", "AVIF", "BMP", "TIFF"]
ANIMATED = {"GIF", "WEBP", "PNG", "AVIF"}  # phone JPEGs can hold extra pictures; those are not frames
MAX_FPS = 50
VIEW_SIZE = 2560


def import_image(source: str | Path, folder: str | Path) -> tuple[str, str, Path] | None:
    """Convert an image or animation, or return None if the file is neither.

    Returns the kind ("image" or "animation"), the format to export to by default, and the
    converted file. A still image also gets view.jpg, a copy for the browser.
    """
    folder = Path(folder)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(source, formats=FORMATS)
    except UnidentifiedImageError:
        return None
    except Image.DecompressionBombError:
        raise EngineError("This image is too large. The limit is about 178 megapixels.") from None
    try:
        with image:
            if min(image.size) < 16:
                raise EngineError("This image is too small to work with.")
            if image.format in ANIMATED and getattr(image, "n_frames", 1) > 1:
                output = folder / "master.mkv"
                _write_animation(image, output)
                return "animation", "gif" if image.format == "GIF" else "webp", output
            kind = "jpg" if image.format in ("JPEG", "MPO") else "webp" if image.format == "WEBP" else "png"
            picture = _to_rgb(ImageOps.exif_transpose(image))
            output = folder / "master.png"
            picture.save(output, compress_level=1)
            picture.thumbnail((VIEW_SIZE, VIEW_SIZE), Image.Resampling.LANCZOS)
            picture.save(folder / "view.jpg", quality=93, subsampling=0)
            return "image", kind, output
    except (OSError, SyntaxError, ValueError) as error:
        raise EngineError(f"This image is damaged and could not be read: {error}") from None


def _to_rgb(image: Image.Image) -> Image.Image:
    """Plain 8-bit sRGB. Transparent parts become white."""
    profile = image.info.get("icc_profile")
    if image.mode.startswith("I"):  # 16-bit greyscale, which convert() would clip
        image = Image.fromarray((np.asarray(image).astype(np.uint32) >> 8).clip(0, 255).astype(np.uint8))
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")
    if profile and image.mode in ("RGB", "L", "CMYK"):
        try:
            image = ImageCms.profileToProfile(
                image, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        except ImageCms.PyCMSError:
            pass  # a broken profile is no reason to refuse the picture
    return image.convert("RGB")


def frame_rate(durations: list[int]) -> Fraction:
    """A steady rate that fits frame durations given in milliseconds."""
    low, high = min(durations), max(durations)
    if high - low <= 10:
        # GIF counts in hundredths, so 30 fps is stored as 30, 30, 40 ms and so on.
        rate = Fraction(1000 * len(durations), sum(durations))
    else:
        rate = Fraction(1000, reduce(gcd, durations))
    return min(rate, Fraction(MAX_FPS))


def _frames(image: Image.Image) -> Iterator[tuple[Image.Image, int]]:
    for index in range(image.n_frames):
        image.seek(index)
        image.load()
        duration = round(image.info.get("duration") or 0)
        yield image, duration if duration > 10 else 100  # as browsers do


def _write_animation(image: Image.Image, output: Path) -> None:
    durations = [duration for _, duration in _frames(image)]
    fps = frame_rate(durations)
    width, height = image.size
    cmd = FFMPEG + [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "ffv1", "-pix_fmt", "bgr0", str(output),
    ]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors)
        try:
            written = elapsed = 0
            for frame, duration in _frames(image):
                elapsed += duration
                until = round(elapsed * fps / 1000)
                if until <= written:
                    continue  # shorter than one frame of the steady rate
                data = _to_rgb(frame.copy()).tobytes()
                try:
                    for _ in range(until - written):
                        proc.stdin.write(data)
                except OSError:
                    break  # FFmpeg stopped early; check_exit reports why
                written = until
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.wait()
            check_exit(proc, errors, "read this animation")
        finally:
            stop_process(proc)
