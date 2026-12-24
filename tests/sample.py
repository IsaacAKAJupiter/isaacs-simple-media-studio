"""Draws a test clip: two textured figures who cross paths, with a tone as audio."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def _texture(seed: int, height: int, width: int, base, cell: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(-45, 45, (height // cell + 1, width // cell + 1, 1))
    image = np.clip(np.array(base) + noise, 0, 255).astype(np.uint8)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)


def figure_masks(t: float, seconds: float, width: int, height: int) -> list[np.ndarray]:
    """True shapes of the back figure and the front figure at time t."""
    unit = height / 1080
    masks = []
    for x_from, x_to, phase in ((0.18, 0.78, 0.0), (0.82, 0.25, 1.5)):
        mask = np.zeros((height, width), np.uint8)
        x = int(width * (x_from + (x_to - x_from) * t / seconds))
        y = int(height * 0.55)
        swing = np.sin(t * 5 + phase) * 70 * unit

        def limb(x0, y0, x1, y1, thick):
            cv2.line(mask, (int(x0), int(y0)), (int(x1), int(y1)), 255, int(thick * unit), cv2.LINE_AA)

        cv2.ellipse(mask, (x, y), (int(85 * unit), int(170 * unit)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, (x, int(y - 225 * unit)), int(70 * unit), 255, -1, cv2.LINE_AA)
        limb(x - 30 * unit, y + 130 * unit, x - 30 * unit + swing, y + 380 * unit, 55)
        limb(x + 30 * unit, y + 130 * unit, x + 30 * unit - swing, y + 380 * unit, 55)
        limb(x - 60 * unit, y - 100 * unit, x - 130 * unit - swing, y + 60 * unit, 40)
        limb(x + 60 * unit, y - 100 * unit, x + 130 * unit - swing, y + 60 * unit, 40)
        masks.append(mask)
    return masks


def make_clip(path: Path, width=1280, height=720, seconds=2.0, fps=30, audio=True) -> Path:
    background = _texture(1, height, width, (95, 120, 90), 24)
    skins = [_texture(2, height, width, (190, 90, 50), 10), _texture(3, height, width, (50, 70, 200), 10)]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=440:duration={seconds}", "-c:a", "aac"]
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:v", "libx264", "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(seconds * fps)):
        frame = background.copy()
        for mask, skin in zip(figure_masks(i / fps, seconds, width, height), skins):
            alpha = mask[:, :, None] / 255
            frame = (frame * (1 - alpha) + skin * alpha).astype(np.uint8)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("Could not create the test clip")
    return path


if __name__ == "__main__":
    out, width, height, seconds = sys.argv[1], *map(float, sys.argv[2:5])
    print(make_clip(Path(out), int(width), int(height), seconds))
