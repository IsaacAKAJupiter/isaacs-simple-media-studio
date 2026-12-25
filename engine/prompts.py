"""Model names and user marks. Kept apart from tracker.py so PyTorch loads only when needed."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .errors import EngineError
from .masks import MaskTrack

_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(
    os.environ.get("STUDIO_CHECKPOINTS")
    or next((p for p in (_ROOT / "checkpoints", _ROOT.parent / "checkpoints") if p.is_dir()), _ROOT / "checkpoints")
)

MODELS = {
    "tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "base_plus": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
}
# Added to a model's name to run it at half resolution: about 5x faster, with rougher edges.
FAST = "_fast"


@dataclass(frozen=True)
class FramePrompt:
    """What the user marked on one frame, in tracking pixels."""

    frame: int  # counted from the start of the clip
    points: tuple[tuple[float, float], ...] = ()
    labels: tuple[int, ...] = ()  # 1 = keep, 0 = exclude, one per point
    box: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1
    # The mask being corrected. Without it, SAM 2 sees only this frame's dots, so a
    # lone "exclude" dot, or a dot on a missed arm, would lose the rest of the subject.
    prior: np.ndarray | None = None

    def correcting(self, track: MaskTrack) -> "FramePrompt":
        """The same marks, applied as a fix to the mask already on this frame."""
        mask = track[self.frame]
        return replace(self, prior=mask if mask.any() else None)

    def check(self, num_frames: int) -> None:
        if not 0 <= self.frame < num_frames:
            raise EngineError(f"Frame {self.frame} is outside this clip.")
        if len(self.points) != len(self.labels) or not set(self.labels) <= {0, 1}:
            raise EngineError("Each dot needs a label: 1 to keep or 0 to exclude.")
        if 1 not in self.labels and self.box is None and self.prior is None:
            raise EngineError("Mark the subject with a keep dot or a box first.")
