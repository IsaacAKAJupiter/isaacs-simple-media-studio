"""Mask storage, clean-up and problem detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .errors import EngineError


class MaskTrack:
    """One on/off mask per frame, stored as bits (about 115 KB per 720p frame)."""

    def __init__(self, num_frames: int, height: int, width: int):
        self.height, self.width = height, width
        self._bits = np.zeros((num_frames, height, (width + 7) // 8), np.uint8)

    def __len__(self) -> int:
        return len(self._bits)

    def __setitem__(self, index: int, mask: np.ndarray) -> None:
        if mask.shape != (self.height, self.width):
            raise ValueError(f"Mask is {mask.shape}, expected {(self.height, self.width)}")
        self._bits[index] = np.packbits(mask.astype(bool), axis=1)

    def __getitem__(self, index: int) -> np.ndarray:
        return np.unpackbits(self._bits[index], axis=1, count=self.width).astype(bool)

    def copy(self) -> "MaskTrack":
        return self._from_bits(self._bits.copy(), self.width)

    def part(self, start: int, count: int) -> "MaskTrack":
        return self._from_bits(self._bits[start:start + count], self.width)

    @classmethod
    def _from_bits(cls, bits: np.ndarray, width: int) -> "MaskTrack":
        track = cls(0, bits.shape[1], width)
        track._bits = bits
        return track

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(f, bits=self._bits, width=self.width)

    @classmethod
    def load(cls, path: str | Path) -> "MaskTrack":
        with np.load(path) as data:
            return cls._from_bits(data["bits"], int(data["width"]))

    def areas(self) -> np.ndarray:
        return np.bitwise_count(self._bits).sum(axis=(1, 2), dtype=np.int64)

    def boxes(self) -> np.ndarray:
        """Subject bounds per frame as x0, y0, x1, y1 (NaN where there is no subject)."""
        return np.array([_subject_box(self[i]) for i in range(len(self))], float).reshape(-1, 4)


class ShapeTrack:
    """A simple shape that follows a box. Can be exported in place of a MaskTrack."""

    def __init__(self, boxes: np.ndarray, frame: tuple[int, int], kind: str = "rect", outline=()):
        """outline, for kind "trace", holds x, y pairs from 0 to 1 across the box."""
        if kind not in ("rect", "rounded", "oval", "trace"):
            raise EngineError(f"Unknown mask shape: {kind}")
        if kind == "trace" and len(outline) < 3:
            raise EngineError("Draw an outline around the subject first.")
        self.boxes, self.kind = boxes, kind
        self.width, self.height = frame
        self.outline = np.asarray(outline, float)

    def __len__(self) -> int:
        return len(self.boxes)

    def __getitem__(self, index: int) -> np.ndarray:
        x, y, w, h = self.boxes[index]
        if self.kind == "trace":
            points = self.outline * (w, h) + (x, y)
        elif self.kind == "oval":
            turn = np.linspace(0, 2 * np.pi, 90, endpoint=False)
            points = np.stack([x + w / 2 + np.cos(turn) * w / 2, y + h / 2 + np.sin(turn) * h / 2], 1)
        else:
            r = min(w, h) * 0.16 if self.kind == "rounded" else 0
            turn = np.linspace(0, np.pi / 2, 12)
            corners = ((x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r), (x + w - r, y + r))
            points = np.concatenate([
                np.stack([cx + r * np.cos(turn + i * np.pi / 2), cy + r * np.sin(turn + i * np.pi / 2)], 1)
                for i, (cx, cy) in enumerate(corners)
            ])
        mask = np.zeros((self.height, self.width), np.uint8)
        cv2.fillPoly(mask, [np.rint(points - 0.5).astype(np.int32)], 1)
        return mask.astype(bool)


def _subject_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Bounds of the mask, ignoring specks under 2% of the largest piece."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return (np.nan,) * 4
    stats = stats[1:]  # row 0 is the background
    area = stats[:, cv2.CC_STAT_AREA]
    kept = stats[area >= area.max() * 0.02]
    x0, y0 = kept[:, cv2.CC_STAT_LEFT], kept[:, cv2.CC_STAT_TOP]
    x1, y1 = x0 + kept[:, cv2.CC_STAT_WIDTH], y0 + kept[:, cv2.CC_STAT_HEIGHT]
    return x0.min(), y0.min(), x1.max(), y1.max()


@dataclass(frozen=True)
class RefineSettings:
    """Sizes are pixels at tracking resolution."""

    close: int = 7
    expand: int = 12
    feather: int = 5


def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def refine(mask: np.ndarray, settings: RefineSettings) -> np.ndarray:
    """Fill gaps, grow the edge outward and soften it. Returns 0-255 alpha."""
    alpha = mask.astype(np.uint8) * 255
    if settings.close > 0:
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, _ellipse(settings.close))
    if settings.expand > 0:
        alpha = cv2.dilate(alpha, _ellipse(settings.expand))
    if settings.feather > 0:
        size = settings.feather * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (size, size), 0)
    return alpha


@dataclass(frozen=True)
class Problem:
    """A run of frames worth checking. Both ends are inclusive."""

    start: int
    end: int
    kind: str  # "missing" or "jump"


def find_problems(track: MaskTrack, size_ratio: float = 1.6, move_ratio: float = 0.5) -> list[Problem]:
    """Flag frames where the subject vanishes, or suddenly changes size or place.

    A jump is a one-frame area change beyond size_ratio, or a move of more than
    move_ratio of the subject's own size.
    """
    areas, boxes = track.areas(), track.boxes()
    missing = np.isnan(boxes[:, 0])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))

    problems: list[Problem] = []
    for i in range(len(track)):
        kind = None
        if missing[i]:
            kind = "missing"
        elif i and not missing[i - 1]:
            big, small = max(areas[i], areas[i - 1]), min(areas[i], areas[i - 1])
            moved = np.hypot(*(centers[i] - centers[i - 1]))
            if big > small * size_ratio or moved > sizes[i - 1] * move_ratio:
                kind = "jump"
        if kind is None:
            continue
        last = problems[-1] if problems else None
        if last and last.kind == kind and i - last.end <= 3:
            problems[-1] = Problem(last.start, i, kind)
        else:
            problems.append(Problem(i, i, kind))
    return problems
