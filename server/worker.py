"""The tracking process, and the server's handle on it.

SAM 2 runs in its own process for two reasons: PyTorch crashes off the main thread on
Windows with Python 3.15, and a crash or driver fault then costs one job, not the server.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
import threading
import traceback
from pathlib import Path
from typing import Callable

import cv2

import engine
from engine import Cancelled, EngineError, FramePrompt, MaskTrack

from .store import info_from_json

_context = multiprocessing.get_context("spawn")


# --- Inside the tracking process ---------------------------------------------------------


class _Service:
    def __init__(self, report: Callable, should_cancel: Callable[[], bool]):
        self.report, self.should_cancel = report, should_cancel
        self.tracker = None
        self.session = None
        self.session_key = None

    def tracker_for(self, model: str):
        if self.tracker is None or self.tracker.model != model:
            self.report(0, 0, "Loading the model")
            self.close_session()
            if self.tracker:
                self.tracker.close()
            self.tracker = None
            self.tracker = engine.Tracker(model)
        return self.tracker

    def close_session(self) -> None:
        if self.session:
            self.session.close()
        self.session = self.session_key = None

    def clip(self, args: dict):
        """Extract the section's frames, or reuse them."""
        folder = Path(args["frames_dir"])
        info = info_from_json(args["info"], Path(args["project_dir"]))
        if not folder.is_dir():
            temp = folder.with_name(folder.name + ".part")
            shutil.rmtree(temp, ignore_errors=True)
            try:
                fps = info.fps
                engine.extract_frames(
                    info, temp, float(args["first"] / fps), float((args["first"] + args["count"]) / fps),
                    on_progress=lambda d, t: self.report(d, t, "Reading frames"),
                    should_cancel=self.should_cancel,
                )
                os.replace(temp, folder)
            finally:
                shutil.rmtree(temp, ignore_errors=True)
        return engine.open_clip(info, folder, args["first"])

    def preview(self, args: dict) -> bytes:
        key = (args["model"], args["frames_dir"])
        if self.session_key != key:
            tracker = self.tracker_for(args["model"])
            self.close_session()
            self.session = tracker.open(self.clip(args))
            self.session_key = key
        prompt = _prompt(args["prompt"], args["track_dir"])
        mask = self.session.preview(prompt)
        return cv2.imencode(".png", mask.astype("uint8") * 255)[1].tobytes()

    def track(self, args: dict) -> dict:
        tracker = self.tracker_for(args["model"])
        self.close_session()
        clip = self.clip(args)
        prompts = [_prompt(p) for p in args["prompts"]]
        with tracker.open(clip) as session:
            masks = session.track(
                [p for p in prompts if p.frame < clip.num_frames],
                lambda d, t: self.report(d, t, "Tracking"), self.should_cancel,
            )
        return {**self._save(masks, args["output"]), "width": clip.width, "height": clip.height}

    def fix(self, args: dict) -> dict:
        tracker = self.tracker_for(args["model"])
        self.close_session()
        clip = self.clip(args)
        masks = MaskTrack.load(args["masks"])
        prompts = [_prompt(p, args["track_dir"]) for p in args["prompts"]]
        redone = []
        with tracker.open(clip) as session:
            for frame in args["frames"]:
                masks, (start, end) = session.retrack(
                    masks, prompts, frame,
                    lambda d, t: self.report(d, t, "Fixing"), self.should_cancel,
                )
                redone.append([start, end])
        return {**self._save(masks, args["output"]), "redone": redone}

    def _save(self, masks: MaskTrack, output: str) -> dict:
        import numpy as np

        Path(output).parent.mkdir(parents=True, exist_ok=True)
        boxes = masks.boxes()
        np.save(Path(output).with_suffix(".boxes.npy"), boxes)
        masks.save(output)
        problems = engine.find_problems(masks)
        return {"frames": len(masks), "problems": [[p.start, p.end, p.kind] for p in problems]}


def _prompt(data: dict, track_dir: str | None = None) -> FramePrompt:
    prior = None
    if data.get("prior"):
        name, index = data["prior"]
        mask = MaskTrack.load(Path(track_dir) / name)[index]
        prior = mask if mask.any() else None
    return FramePrompt(
        data["frame"],
        tuple((p[0], p[1]) for p in data["points"]),
        tuple(int(p[2]) for p in data["points"]),
        tuple(data["box"]) if data.get("box") else None,
        prior,
    )


def _main(connection, cancel) -> None:
    service = _Service(lambda *p: connection.send(("progress", p)), cancel.is_set)
    while True:
        try:
            operation, args = connection.recv()
        except (EOFError, OSError, KeyboardInterrupt):
            return
        try:
            connection.send(("done", getattr(service, operation)(args)))
        except Cancelled:
            connection.send(("cancelled", None))
        except EngineError as error:
            connection.send(("failed", str(error)))
        except Exception as error:
            traceback.print_exc()
            connection.send(("failed", f"Tracking failed: {error}"))


# --- Inside the server -------------------------------------------------------------------


class Worker:
    """Starts the tracking process when first needed, and again if it dies."""

    def __init__(self):
        self.lock = threading.Lock()  # one request at a time
        self._process = self._connection = None
        self._cancel = _context.Event()

    def call(
        self,
        operation: str,
        args: dict,
        on_progress: Callable[[int, int, str], None] = lambda *_: None,
        should_cancel: Callable[[], bool] = lambda: False,
    ):
        """Run one operation. The caller must hold self.lock."""
        self._cancel.clear()
        if self._process is None or not self._process.is_alive():
            self._connection, remote = _context.Pipe()
            self._process = _context.Process(target=_main, args=(remote, self._cancel), daemon=True)
            self._process.start()
            remote.close()
        try:
            self._connection.send((operation, args))
            while True:
                if should_cancel():
                    self._cancel.set()
                if not self._connection.poll(0.1):
                    if not self._process.is_alive():
                        raise EOFError
                    continue
                kind, value = self._connection.recv()
                if kind == "progress":
                    on_progress(*value)
                elif kind == "done":
                    return value
                elif kind == "cancelled":
                    raise Cancelled()
                else:
                    raise EngineError(value)
        except (EOFError, OSError):
            self._process = None
            raise EngineError("The tracking process stopped unexpectedly. Try again.") from None

    @property
    def running(self) -> bool:
        process = self._process
        return process is not None and process.is_alive()

    def stop(self) -> None:
        if self.running:
            self._process.terminate()
            self._process.join(5)
        self._process = None
