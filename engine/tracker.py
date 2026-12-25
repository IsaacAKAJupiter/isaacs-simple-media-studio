"""SAM 2.1 video tracking."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image

from .errors import Cancelled, EngineError
from .masks import MaskTrack
from .media import Clip, Progress, ShouldCancel
from .prompts import CHECKPOINTS, FAST, MODELS, FramePrompt

_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"

# SAM 2 looks back at most 15 frames; older per-frame results only use up memory.
_MEMORY_FRAMES = 16
# A re-track stops once it has matched the old masks this closely for this many frames.
_SETTLED_IOU, _SETTLED_FRAMES = 0.985, 8
_FAST_SIZE = 512  # SAM 2 normally works at 1024

_faster_half: bool | None = None  # which precision suits this card, once measured


class _LazyFrames:
    """Stands in for SAM 2's in-memory frame tensor, which needs 12.6 MB per frame.

    Keeps a few frames and decodes the next ones in the background.
    """

    def __init__(self, clip: Clip, image_size: int):
        self.clip, self.image_size = clip, image_size
        self._pool = ThreadPoolExecutor(2, thread_name_prefix="frames")
        self._cache: OrderedDict[int, Future] = OrderedDict()
        self._last = 0
        self._mean = np.array((0.485, 0.456, 0.406), np.float32)[:, None, None]
        self._std = np.array((0.229, 0.224, 0.225), np.float32)[:, None, None]

    def __len__(self) -> int:
        return self.clip.num_frames

    def __getitem__(self, index: int) -> torch.Tensor:
        step = -1 if index < self._last else 1
        self._last = index
        wanted = self._request(index)
        for ahead in (index + step, index + step * 2):
            if 0 <= ahead < len(self):
                self._request(ahead)
        while len(self._cache) > 6:
            self._cache.popitem(last=False)[1].cancel()
        return torch.from_numpy(wanted.result())

    def _request(self, index: int) -> Future:
        if index not in self._cache:
            self._cache[index] = self._pool.submit(self._load, index)
        self._cache.move_to_end(index)
        return self._cache[index]

    def _load(self, index: int) -> np.ndarray:
        # NumPy only: PyTorch calls from two loader threads at once crashed Python on Windows.
        # Same steps and precision as sam2.utils.misc, so masks come out identical.
        with Image.open(self.clip.frame_path(index)) as image:
            pixels = np.array(image.convert("RGB").resize((self.image_size, self.image_size)))
        scaled = (pixels / 255.0).astype(np.float32).transpose(2, 0, 1)
        return np.ascontiguousarray((scaled - self._mean) / self._std)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._cache.clear()


class Tracker:
    """Holds one loaded model and lets one job at a time use the GPU."""

    def __init__(
        self, model: str = "tiny", checkpoints: str | Path | None = None, half: bool | None = None
    ):
        """half forces 16-bit (True) or 32-bit (False) maths. Otherwise STUDIO_PRECISION decides,
        or the faster one is used. Add FAST to the model's name for half resolution."""
        name = model.removesuffix(FAST)
        if name not in MODELS:
            raise EngineError(f"Unknown model '{model}'. Choose from: {', '.join(MODELS)}.")
        _check_thread()
        if half is None:
            half = _chosen_precision()
        self.model = model
        self.lock = threading.RLock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        folder = Path(checkpoints or CHECKPOINTS)
        filename, config = MODELS[name]
        path = folder / filename
        if not path.is_file():
            raise EngineError(f"Model file not found: {path}. Download it from {_URL}{filename}")

        import sam2.sam2_video_predictor as sam2_video
        from sam2.build_sam import build_sam2_video_predictor

        self._sam2_video = sam2_video
        sam2_video.tqdm = lambda items, **_: items  # progress is reported through callbacks
        self.predictor = build_sam2_video_predictor(
            config, str(path), device=self.device,
            hydra_overrides_extra=[f"++model.image_size={_FAST_SIZE}"] if name != model else [],
        )
        self.half = False
        if self.device.type == "cuda":
            self.half = self._half_is_faster() if half is None else half

    def open(self, clip: Clip, low_vram: bool = False) -> "TrackSession":
        return TrackSession(self, clip, low_vram)

    def close(self) -> None:
        with self.lock:
            self.predictor = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def inference(self):
        if self.half:
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _half_is_faster(self) -> bool:
        """Track a few blank frames both ways, once per process.

        Timing a single calculation is not enough: 16-bit wins that on a GTX 1060, yet the whole
        model runs 11x slower there.
        """
        global _faster_half
        if torch.cuda.get_device_capability()[0] < 7:
            return False  # GTX 10 cards and older; measuring takes them half a minute
        if _faster_half is None:
            size = self.predictor.image_size
            clip = SimpleNamespace(frames_dir="", height=size, width=size)
            box = np.array((0.3, 0.3, 0.7, 0.7), np.float32) * size
            timings = []
            try:
                for self.half in (False, True):
                    with torch.inference_mode(), self.inference():
                        state = self.new_state(clip, torch.zeros(3, 3, size, size), False)
                        self.predictor.add_new_points_or_box(state, 0, 1, box=box)
                        ends = []
                        for _ in self.predictor.propagate_in_video(state):
                            torch.cuda.synchronize()
                            ends.append(time.perf_counter())
                    timings.append(min(np.diff(ends)))
            except torch.cuda.OutOfMemoryError:
                return False  # tracking itself uses less memory when it runs out
            _faster_half = bool(timings[1] < timings[0])
        return _faster_half

    def new_state(self, clip: Clip, frames: _LazyFrames, offload: bool) -> dict:
        original = self._sam2_video.load_video_frames
        self._sam2_video.load_video_frames = lambda **_: (frames, clip.height, clip.width)
        try:
            return self.predictor.init_state(
                video_path=clip.frames_dir, offload_video_to_cpu=True, offload_state_to_cpu=offload
            )
        finally:
            self._sam2_video.load_video_frames = original


class TrackSession:
    """Previews, tracks and corrects one subject in one clip."""

    def __init__(self, tracker: Tracker, clip: Clip, low_vram: bool = False):
        self.tracker, self.clip = tracker, clip
        self._offload = low_vram or tracker.device.type != "cuda"
        self._frames = _LazyFrames(clip, tracker.predictor.image_size)
        self._state: dict | None = None

    def __enter__(self) -> "TrackSession":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        with self.tracker.lock:
            self._state = None
            self._frames.close()
            if self.tracker.device.type == "cuda":
                torch.cuda.empty_cache()

    def preview(self, prompt: FramePrompt) -> np.ndarray:
        """The mask these marks give on their own frame, without tracking."""
        prompt.check(self.clip.num_frames)
        return self._run(lambda: self._apply(prompt))

    def track(
        self,
        prompts: list[FramePrompt],
        on_progress: Progress | None = None,
        should_cancel: ShouldCancel | None = None,
    ) -> MaskTrack:
        """Track through the whole clip, starting from the earliest marked frame."""
        prompts = self._checked(prompts)
        first, total = prompts[0].frame, self.clip.num_frames

        def job() -> MaskTrack:
            result = MaskTrack(total, self.clip.height, self.clip.width)
            done: set[int] = set()

            def store(index: int, mask: np.ndarray) -> bool:
                result[index] = mask
                done.add(index)
                if on_progress:
                    on_progress(len(done), total)
                return False

            for prompt in prompts:
                self._apply(prompt)
            self._propagate(first, False, store, should_cancel)
            if first > 0:
                self._propagate(first, True, store, should_cancel)
            return result

        return self._run(job)

    def retrack(
        self,
        track: MaskTrack,
        prompts: list[FramePrompt],
        frame: int,
        on_progress: Progress | None = None,
        should_cancel: ShouldCancel | None = None,
    ) -> tuple[MaskTrack, tuple[int, int]]:
        """Apply a new or changed prompt on one frame, working outwards from it.

        Stops in each direction once the masks match the old ones again. prompts
        is the full list, including the changed one. Returns new masks and the
        inclusive range of frames that were redone.
        """
        prompts = self._checked(prompts)
        if frame not in {p.frame for p in prompts}:
            raise EngineError(f"There are no marks on frame {frame}.")

        def job() -> tuple[MaskTrack, tuple[int, int]]:
            result = track.copy()
            done: set[int] = set()
            settled = 0

            def store(index: int, mask: np.ndarray) -> bool:
                nonlocal settled
                settled = settled + 1 if _iou(mask, track[index]) >= _SETTLED_IOU else 0
                result[index] = mask
                done.add(index)
                if on_progress:
                    on_progress(len(done), self.clip.num_frames)
                return settled >= _SETTLED_FRAMES

            for prompt in prompts:
                self._apply(prompt)
            self._propagate(frame, False, store, should_cancel)
            settled = 0
            if frame > 0:
                self._propagate(frame, True, store, should_cancel)
            return result, (min(done), max(done))

        return self._run(job)

    def _checked(self, prompts: list[FramePrompt]) -> list[FramePrompt]:
        if not prompts:
            raise EngineError("Mark the subject on at least one frame first.")
        if len({p.frame for p in prompts}) != len(prompts):
            raise EngineError("Combine marks on the same frame into one prompt.")
        for prompt in prompts:
            prompt.check(self.clip.num_frames)
        return sorted(prompts, key=lambda p: p.frame)

    def _run(self, job: Callable):
        """Run on the GPU with a clean slate, using less VRAM if it runs out."""
        _check_thread()
        with self.tracker.lock, torch.inference_mode(), self.tracker.inference():
            while True:
                try:
                    if self._state is None:
                        self._state = self.tracker.new_state(self.clip, self._frames, self._offload)
                    self.tracker.predictor.reset_state(self._state)
                    return job()
                except torch.cuda.OutOfMemoryError:
                    self._state = None
                    if self._offload:
                        raise EngineError(
                            "The graphics card ran out of memory. Close other apps using it, "
                            "or choose a smaller model."
                        ) from None
                    self._offload = True
                torch.cuda.empty_cache()

    def _apply(self, prompt: FramePrompt) -> np.ndarray:
        predictor, target = self.tracker.predictor, dict(
            inference_state=self._state, frame_idx=prompt.frame, obj_id=1
        )
        logits, points, labels = None, prompt.points, prompt.labels
        if prompt.prior is not None:
            if points and 1 not in labels and prompt.box is None:
                # SAM 2 returns an empty mask for exclude dots alone.
                points, labels = (*points, _keep_point(prompt.prior, points)), (*labels, 1)
            logits = predictor.add_new_mask(**target, mask=torch.from_numpy(prompt.prior))[2]
        if points or prompt.box is not None:
            logits = predictor.add_new_points_or_box(
                **target,
                points=np.array(points, np.float32) if points else None,
                labels=np.array(labels, np.int32) if points else None,
                box=np.array(prompt.box, np.float32) if prompt.box is not None else None,
            )[2]
        return _to_mask(logits)

    def _propagate(
        self,
        start: int,
        reverse: bool,
        store: Callable[[int, np.ndarray], bool],
        should_cancel: ShouldCancel | None,
    ) -> None:
        step = -1 if reverse else 1
        for index, _, logits in self.tracker.predictor.propagate_in_video(
            self._state, start_frame_idx=start, reverse=reverse
        ):
            if should_cancel and should_cancel():
                raise Cancelled()
            if store(index, _to_mask(logits)):
                break
            # The frames beside the start are kept: the reverse pass looks at them.
            old = index - step * _MEMORY_FRAMES
            if abs(old - start) > _MEMORY_FRAMES:
                self._state["output_dict_per_obj"][0]["non_cond_frame_outputs"].pop(old, None)


def _check_thread() -> None:
    # Seen with PyTorch 2.14.1 on Python 3.15.2: any real work off the main thread kills Python.
    if (
        sys.platform == "win32" and sys.version_info >= (3, 15)
        and threading.current_thread() is not threading.main_thread()
    ):
        raise EngineError("On Windows with Python 3.15, tracking must run on a process's main thread.")


def measured_precision() -> str | None:
    """What was measured in this process, as a STUDIO_PRECISION value."""
    return None if _faster_half is None else "16" if _faster_half else "32"


def _chosen_precision() -> bool | None:
    value = os.environ.get("STUDIO_PRECISION") or "auto"
    if value not in ("auto", "16", "32"):
        raise EngineError(f"STUDIO_PRECISION must be auto, 16 or 32, not '{value}'.")
    return None if value == "auto" else value == "16"


def _keep_point(mask: np.ndarray, excluded: tuple) -> tuple[float, float]:
    """A spot well inside the mask and away from the exclude dots."""
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    height, width = mask.shape
    hit = {
        int(pieces[min(max(int(y), 0), height - 1), min(max(int(x), 0), width - 1)]) for x, y in excluded
    }
    sizes = stats[:, cv2.CC_STAT_AREA]
    clean = [i for i in range(1, len(sizes)) if i not in hit and sizes[i] >= sizes[1:].max() * 0.1]
    area = np.isin(pieces, clean) if clean else mask
    depth = cv2.distanceTransform(np.pad(area, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.mgrid[:height, :width]
    away = np.min([np.hypot(xs - x, ys - y) for x, y in excluded], axis=0)
    y, x = np.unravel_index(np.argmax(depth * np.sqrt(away)), mask.shape)
    return float(x), float(y)


def _to_mask(logits: torch.Tensor) -> np.ndarray:
    return (logits[0, 0] > 0.0).cpu().numpy()


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap from 0 to 1. Two empty masks count as 0: a lost subject is not settled."""
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0
