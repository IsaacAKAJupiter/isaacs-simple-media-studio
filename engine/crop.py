"""Crop paths: one x, y, width, height row per frame, in tracking pixels."""

from __future__ import annotations

import numpy as np

from .errors import EngineError

MIN_SIZE = 16


def _smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing over time. Looks both ways, so the crop does not lag behind."""
    if sigma <= 0 or len(values) < 2:
        return values.copy()
    radius = int(np.ceil(sigma * 3))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    return np.convolve(np.pad(values, radius, mode="edge"), kernel / kernel.sum(), mode="valid")


def _contain(center: np.ndarray, low: np.ndarray, high: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Shift the box just enough to hold the subject, wherever the subject fits."""
    fits = high - low <= size
    return np.where(fits, np.minimum(np.maximum(center, high - size / 2), low + size / 2), center)


def _fit_size(w, h, frame: tuple[int, int], aspect: float | None):
    """Grow to the wanted shape, then shrink to fit inside the frame."""
    w, h = np.maximum(w, MIN_SIZE), np.maximum(h, MIN_SIZE)
    if not aspect:
        return np.minimum(w, frame[0]), np.minimum(h, frame[1])
    w, h = np.maximum(w, h * aspect), np.maximum(h, w / aspect)
    shrink = np.minimum(1.0, np.minimum(frame[0] / w, frame[1] / h))
    return w * shrink, h * shrink


def _place(cx, cy, w, h, frame: tuple[int, int]) -> np.ndarray:
    x = np.clip(cx - w / 2, 0, frame[0] - w)
    y = np.clip(cy - h / 2, 0, frame[1] - h)
    return np.stack([x, y, w, h], axis=1)


def crop_boxes(
    subject: np.ndarray,
    frame: tuple[int, int],
    fps: float,
    pad: float = 20,
    smooth_seconds: float = 0.25,
    fixed_size: bool = True,
    aspect: float | None = None,
) -> np.ndarray:
    """Follow the subject. subject comes from MaskTrack.boxes(); frame is width, height.

    fixed_size uses the largest subject size throughout, so the zoom never
    changes; otherwise the box also follows the subject's size. aspect
    (width / height) grows the box to fit an output shape.
    """
    found = np.flatnonzero(~np.isnan(subject[:, 0]))
    if len(found) == 0:
        raise EngineError("The subject was not found in any frame, so there is nothing to crop to.")
    every = np.arange(len(subject))
    x0, y0, x1, y1 = (np.interp(every, found, subject[found, k]) for k in range(4))

    sigma = smooth_seconds * fps
    w, h = x1 - x0 + pad * 2, y1 - y0 + pad * 2
    if fixed_size:
        w, h = np.full_like(w, w.max()), np.full_like(h, h.max())
    else:
        w, h = _smooth(w, sigma), _smooth(h, sigma)
    w, h = _fit_size(w, h, frame, aspect)
    cx = _contain(_smooth((x0 + x1) / 2, sigma), x0, x1, w)
    cy = _contain(_smooth((y0 + y1) / 2, sigma), y0, y1, h)
    return _place(cx, cy, w, h, frame)


def _between(rows: np.ndarray, count: int) -> np.ndarray:
    """Interpolate rows of (frame, values...) over every frame, holding the ends."""
    rows = rows[np.argsort(rows[:, 0])]
    every = np.arange(count)
    return np.stack([np.interp(every, rows[:, 0], rows[:, k]) for k in range(1, rows.shape[1])], axis=1)


def adjust_boxes(
    boxes: np.ndarray, adjustments, frame: tuple[int, int], aspect: float | None = None
) -> np.ndarray:
    """Nudge a crop path. Each adjustment is frame, dx, dy, width factor, height factor.

    One adjustment shifts the whole path; with several, it moves smoothly between them.
    """
    if not len(adjustments):
        return boxes
    dx, dy, fw, fh = _between(np.asarray(adjustments, float), len(boxes)).T
    x, y, w, h = boxes.T
    cx, cy = x + w / 2 + dx, y + h / 2 + dy
    return _place(cx, cy, *_fit_size(w * fw, h * fh, frame, aspect), frame)


def keyframe_boxes(
    keyframes, count: int, frame: tuple[int, int], aspect: float | None = None
) -> np.ndarray:
    """A hand-made path. Each keyframe is frame, x, y, width, height."""
    x, y, w, h = _between(np.asarray(keyframes, float), count).T
    return _place(x + w / 2, y + h / 2, *_fit_size(w, h, frame, aspect), frame)
