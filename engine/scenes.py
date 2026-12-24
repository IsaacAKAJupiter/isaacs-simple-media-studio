"""Finding hard cuts.

Works like PySceneDetect's adaptive detector: every frame is compared with the one
before it, and a cut must stand out from the frames around it. Steady camera or
subject movement raises all nearby scores together, so it is not mistaken for a cut.
"""

from __future__ import annotations

import cv2
import numpy as np

from .errors import Cancelled
from .media import Progress, ShouldCancel, VideoInfo, read_frames


def scene_scores(
    info: VideoInfo, on_progress: Progress | None = None, should_cancel: ShouldCancel | None = None
) -> np.ndarray:
    """How much each frame differs from the previous one (0 to 255). The slow part."""
    width = 160
    height = max(2, round(info.height * width / info.width / 2) * 2)
    scores, previous = [], None
    for frame in read_frames(info, size=(width, height)):
        if should_cancel and should_cancel():
            raise Cancelled()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int16)
        if previous is None:
            scores.append(0.0)
        else:
            change = np.abs(hsv - previous)
            change[:, :, 0] = np.minimum(change[:, :, 0], 180 - change[:, :, 0])  # hue wraps round
            scores.append(float(change.mean()))
        previous = hsv
        if on_progress and len(scores) % 15 == 0:
            on_progress(min(len(scores), info.num_frames), info.num_frames)
    return np.array(scores, np.float32)


def find_cuts(scores: np.ndarray, sensitivity: float = 50, min_frames: int = 15) -> list[int]:
    """First frame of each new scene. Sensitivity runs from 0 to 100."""
    lean = (50 - sensitivity) / 50
    ratio, minimum = 3.0 * 2**lean, 15.0 * 2.5**lean
    padded = np.pad(scores, 2)
    around = (padded[:-4] + padded[1:-3] + padded[3:-1] + padded[4:]) / 4
    strong = (scores >= minimum) & (scores >= ratio * np.maximum(around, 1.0))

    cuts: list[int] = []
    for i in np.flatnonzero(strong):
        if i - (cuts[-1] if cuts else 0) >= min_frames and len(scores) - i >= min_frames:
            cuts.append(int(i))
    return cuts
