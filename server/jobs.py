"""Background jobs: one queue for the graphics card, one for FFmpeg work."""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

from engine import Cancelled, EngineError

from .store import NotFound, new_id

ACTIVE = ("queued", "running")


@dataclass
class Job:
    project: str
    kind: str  # track, fix, export, proxy or scenes
    title: str
    run: Callable[["Job"], object]
    section: str | None = None
    id: str = field(default_factory=new_id)
    status: str = "queued"  # queued, running, done, failed or cancelled
    message: str = "Waiting"
    done: int = 0
    total: int = 0
    result: object = None
    error: str | None = None
    started: float | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def progress(self, done: int, total: int, message: str | None = None) -> None:
        if message and message != self.message:
            self.message, self.started = message, time.time()
        self.done, self.total = done, total

    def view(self) -> dict:
        names = ("id", "project", "kind", "title", "section", "status", "message", "done", "total",
                 "result", "error")
        left = None
        if self.status == "running" and self.started and self.done > 5 and self.total:
            left = (time.time() - self.started) / self.done * (self.total - self.done)
        return {**{n: getattr(self, n) for n in names}, "seconds_left": left}


class Jobs:
    def __init__(self):
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._lanes = {"gpu": queue.Queue(), "cpu": queue.Queue()}
        for lane in self._lanes.values():
            threading.Thread(target=self._work, args=(lane,), daemon=True).start()

    def add(self, lane: str, job: Job) -> Job:
        with self._lock:
            self._jobs[job.id] = job
            for old in [j for j in self._jobs.values() if j.status not in ACTIVE][:-100]:
                del self._jobs[old.id]
        self._lanes[lane].put(job)
        return job

    def list(self, project: str) -> list[dict]:
        with self._lock:
            return [j.view() for j in self._jobs.values() if j.project == project]

    def active(self, project: str) -> bool:
        with self._lock:
            return any(j.project == project and j.status in ACTIVE for j in self._jobs.values())

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFound("This job no longer exists.")
            job.cancel.set()
            if job.status == "queued":
                job.status, job.message = "cancelled", "Cancelled"

    def _work(self, lane: queue.Queue) -> None:
        while True:
            job = lane.get()
            with self._lock:
                if job.status != "queued":
                    continue
                job.status, job.message, job.started = "running", "Starting", time.time()
            try:
                job.result = job.run(job)
                job.status, job.message = "done", "Done"
            except Cancelled:
                job.status, job.message = "cancelled", "Cancelled"
            except EngineError as error:
                job.error, job.status, job.message = str(error), "failed", "Failed"
            except Exception as error:
                traceback.print_exc()
                job.error, job.status, job.message = f"Unexpected error: {error}", "failed", "Failed"
