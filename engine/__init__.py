"""Video subject isolation engine: no windows, no console prompts, no sys.exit."""

from .crop import adjust_boxes, crop_boxes, keyframe_boxes
from .errors import Cancelled, EngineError
from .images import import_image
from .masks import MaskTrack, Problem, RefineSettings, ShapeTrack, find_problems, refine
from .media import (
    Clip, VideoInfo, extract_frames, make_proxy, open_clip, probe, section_frames, tracking_size,
)
from .prompts import CHECKPOINTS, FAST, MODELS, FramePrompt
from .render import ExportSettings, export_clip, output_size
from .scenes import find_cuts, scene_scores

__all__ = [
    "CHECKPOINTS", "FAST", "MODELS", "Cancelled", "Clip", "EngineError", "ExportSettings", "FramePrompt", "MaskTrack",
    "Problem", "RefineSettings", "ShapeTrack", "TrackSession", "Tracker", "VideoInfo",
    "adjust_boxes", "crop_boxes", "export_clip", "extract_frames", "find_cuts", "find_problems",
    "import_image", "keyframe_boxes", "make_proxy", "open_clip", "output_size", "probe", "refine", "scene_scores",
    "section_frames", "tracking_size",
]


def __getattr__(name: str):
    # PyTorch takes seconds to load, and only the tracking process needs it.
    if name in ("Tracker", "TrackSession"):
        from . import tracker

        return getattr(tracker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
