"""Turning the page's description of a section into something the engine can export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

import engine
from engine import Clip, EngineError, ExportSettings, MaskTrack, RefineSettings, ShapeTrack

from .store import FORMATS, Project, Track

PRESETS = {"9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350), "16:9": (1920, 1080)}

Row5 = tuple[float, float, float, float, float]


class Marks(BaseModel):
    """What the user marked on one frame, in source pixels."""

    points: list[tuple[float, float, int]] = []  # x, y, 1 = keep or 0 = exclude
    box: tuple[float, float, float, float] | None = None

    def prompt(self, frame: int, scale: tuple[float, float], prior=None) -> dict:
        sx, sy = scale
        box = self.box and [self.box[0] * sx, self.box[1] * sy, self.box[2] * sx, self.box[3] * sy]
        return {
            "frame": frame, "points": [[x * sx, y * sy, label] for x, y, label in self.points],
            "box": box, "prior": prior,
        }


class Section(BaseModel):
    """Positions are source frames and source pixels; pad and mask sizes are pixels at 1280 wide."""

    id: str = Field(max_length=40)
    name: str = Field("Section", max_length=120)
    first: int = Field(ge=0)
    count: int = Field(ge=1)
    track: str | None = None

    framing: Literal["crop", "full"] = "crop"
    size: Literal["auto", "source", "custom", "9:16", "1:1", "4:5", "16:9"] = "auto"
    custom: tuple[int, int] = (1080, 1920)
    pad: float = Field(20, ge=0, le=600)
    smooth: float = Field(0.25, ge=0, le=5)
    fixed: bool = True
    adjust: list[Row5] = []  # frame, dx, dy, width factor, height factor; used with a track
    keys: list[Row5] = []  # frame, x, y, width, height; used without one

    mask: Literal["subject", "rect", "rounded", "oval", "trace", "none"] = "subject"
    outline: list[tuple[float, float]] = []
    opacity: float = Field(1, ge=0, le=1)
    close: int = Field(7, ge=0, le=60)
    expand: int = Field(12, ge=0, le=100)
    feather: int = Field(5, ge=0, le=60)

    format: Literal["mp4", "gif", "webp", "png", "jpg"] = "mp4"
    transparent: bool = False


@dataclass
class Resolved:
    clip: Clip
    boxes: np.ndarray | None  # crop path, tracking pixels
    shape_boxes: np.ndarray  # the box before it is grown to the output shape
    size: tuple[int, int] | None
    masks: MaskTrack | ShapeTrack | None
    settings: ExportSettings
    suffix: str

    @property
    def output_size(self) -> tuple[int, int]:
        return engine.output_size(self.clip, self.boxes, self.size, self.suffix)

    @property
    def scale(self) -> np.ndarray:
        """Tracking pixels to source pixels, for x, y, width, height."""
        info = self.clip.info
        return np.tile([info.width / self.clip.width, info.height / self.clip.height], 2)


def resolve(project: Project, section: Section, with_masks: bool = True) -> Resolved:
    info = project.info
    if section.format not in FORMATS[project.kind]:
        raise EngineError(f"This project cannot be saved as {section.format.upper()}.")
    first, count = section.first, min(section.count, info.num_frames - section.first)
    if count < 1:
        raise EngineError("This section starts after the end of the video.")

    track = Track(project, section.track) if section.track else None
    if track:
        offset = first - track.meta["first"]
        spare = track.meta["frames"] - offset
        # The last frame or two of a file often do not exist, whatever its header says.
        if offset < 0 or spare < 1 or spare < count - 2:
            raise EngineError(f"{section.name} was made longer after tracking. Track it again.")
        count = min(count, spare)
        frame = track.meta["width"], track.meta["height"]
    else:
        frame = engine.tracking_size(info)
    clip = Clip(info, first, count, *frame)
    to_track = np.array([frame[0] / info.width, frame[1] / info.height])

    size = aspect = None
    if section.framing == "crop" and section.size != "auto":
        size = {**PRESETS, "source": (info.width, info.height), "custom": section.custom}[section.size]
        if not all(64 <= v <= 3840 for v in size) and section.size == "custom":
            raise EngineError("Custom sizes must be between 64 and 3840 pixels.")
        aspect = size[0] / size[1]

    def path(shape: float | None) -> np.ndarray:
        if track:
            subject = track.boxes()[offset:offset + count]
            boxes = engine.crop_boxes(
                subject, frame, float(info.fps), section.pad, section.smooth, section.fixed, shape
            )
            rows = [
                (f - first, dx * to_track[0], dy * to_track[1], fw, fh)
                for f, dx, dy, fw, fh in section.adjust
            ]
            return engine.adjust_boxes(boxes, rows, frame, shape)
        rows = [
            (f - first, x * to_track[0], y * to_track[1], w * to_track[0], h * to_track[1])
            for f, x, y, w, h in section.keys
        ] or [(0, 0, 0, *frame)]
        return engine.keyframe_boxes(rows, count, frame, shape)

    try:
        shape_boxes = path(None)
        boxes = path(aspect) if section.framing == "crop" else None
    except EngineError:
        if section.framing == "crop":
            raise
        shape_boxes, boxes = np.tile([0.0, 0.0, *frame], (count, 1)), None

    masks = None
    if with_masks and section.mask == "subject":
        if not track:
            raise EngineError(f"Track the subject in {section.name} first, or choose another mask.")
        masks = track.masks().part(offset, count)
    elif with_masks and section.mask != "none":
        masks = ShapeTrack(shape_boxes, frame, section.mask, section.outline)

    # Closing gaps only makes sense for tracked masks.
    close = section.close if section.mask == "subject" else 0
    settings = ExportSettings(RefineSettings(close, section.expand, section.feather), section.opacity, section.transparent)
    return Resolved(clip, boxes, shape_boxes, size, masks, settings, f".{section.format}")
