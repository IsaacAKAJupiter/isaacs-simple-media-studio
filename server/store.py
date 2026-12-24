"""Projects on disk. Everything lives in one folder per project, as plain files.

data/projects/<id>/
    project.json        name, source file and what FFmpeg said about it
    state.json          the editor's sections and settings, owned by the web page
    source.*            the uploaded file
    master.*            what the engine reads instead, for images and animations
    proxy.mp4, view.jpg browser copy, if the source needs one
    scenes.npy          per-frame scene-change scores
    frames/<first>_<count>/   extracted frames, reused between runs
    tracks/<id>/        track.json, plus masks, priors and subject boxes per version
    exports/            finished videos
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine import EngineError, MaskTrack, VideoInfo, import_image, probe

DATA = Path(os.environ.get("STUDIO_DATA") or Path(__file__).resolve().parents[1] / "data")
FORMATS = {
    "video": ("mp4", "gif", "webp"), "animation": ("mp4", "gif", "webp"), "image": ("png", "jpg", "webp"),
}
_ID = re.compile(r"[0-9a-f]{12}")


class NotFound(EngineError):
    pass


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def check_id(value: str) -> str:
    """Ids become folder names, so nothing else may get through."""
    if not _ID.fullmatch(value):
        raise NotFound("Not found.")
    return value


def write_json(path: Path, value) -> None:
    """Replace the file in one step, so a crash cannot leave half of it."""
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    temp.write_text(json.dumps(value), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:  # Windows: someone is reading the old file right now
            if attempt == 19:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(0.02)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def info_to_json(info: VideoInfo) -> dict:
    return {**asdict(info), "fps": str(info.fps), "path": Path(info.path).name}


def info_from_json(data: dict, folder: Path) -> VideoInfo:
    return VideoInfo(**{**data, "fps": Fraction(data["fps"]), "path": str(folder / data["path"])})


class Project:
    def __init__(self, project_id: str):
        self.id = check_id(project_id)
        self.dir = DATA / "projects" / self.id
        self.meta = read_json(self.dir / "project.json")
        if self.meta is None:
            raise NotFound("This project no longer exists.")

    @classmethod
    def create(cls, name: str, source: Path) -> "Project":
        """Register an uploaded file, already saved as source.* in its own project folder."""
        folder = source.parent
        kind, default, readable = import_image(source, folder) or ("video", "mp4", source)
        info = probe(readable)
        write_json(folder / "project.json", {
            "id": folder.name, "name": name, "created": time.time(), "info": info_to_json(info),
            "kind": kind, "format": default,
        })
        return cls(folder.name)

    @property
    def info(self) -> VideoInfo:
        return info_from_json(self.meta["info"], self.dir)

    @property
    def kind(self) -> str:
        """video, animation or image."""
        return self.meta.get("kind", "video")

    @property
    def view(self) -> Path | None:
        """What the browser should show, or None while the copy is still being made."""
        if self.kind == "image":
            return self.dir / "view.jpg"
        if self.info.browser_ok:
            return Path(self.info.path)
        proxy = self.dir / "proxy.mp4"
        return proxy if proxy.is_file() else None

    def rename(self, name: str) -> None:
        self.meta["name"] = name
        write_json(self.dir / "project.json", self.meta)

    def delete(self) -> None:
        shutil.rmtree(self.dir)

    def summary(self) -> dict:
        info = self.info
        return {
            "id": self.id, "name": self.meta["name"], "created": self.meta["created"],
            "width": info.width, "height": info.height, "fps": float(info.fps),
            "frames": info.num_frames, "duration": info.duration, "audio": info.has_audio,
            "ready": self.view is not None,
            "kind": self.kind, "format": self.meta.get("format", "mp4"), "formats": FORMATS[self.kind],
        }

    def details(self) -> dict:
        return {
            **self.summary(),
            "state": read_json(self.dir / "state.json"),
            "tracks": [t.meta for t in self.tracks()],
            "exports": self.exports(),
            "scenes": (self.dir / "scenes.npy").is_file(),
        }

    def tracks(self) -> list["Track"]:
        return [Track(self, p.parent.name) for p in sorted((self.dir / "tracks").glob("*/track.json"))]

    def exports(self) -> list[dict]:
        files = [p for p in (self.dir / "exports").glob("*.*") if ".part" not in p.name]
        stats = sorted(((p.stat(), p.name) for p in files), key=lambda s: -s[0].st_mtime)
        return [{"name": name, "size": s.st_size, "created": s.st_mtime} for s, name in stats]

    def export_path(self, name: str) -> Path:
        if name not in {e["name"] for e in self.exports()}:
            raise NotFound("This export no longer exists.")
        return self.dir / "exports" / name

    def tidy(self) -> None:
        """Remove tracks and frames that no section uses any more. Call when nothing is running."""
        state = read_json(self.dir / "state.json")
        if not state:
            return
        used = {s.get("track") for s in state.get("sections", [])}
        sections = {s.get("id") for s in state.get("sections", [])}
        keep_frames = set()
        for track in self.tracks():
            # A track can finish while the page is closed; it is then claimed by its section.
            if track.id in used or (
                track.meta["section"] in sections and time.time() - track.meta["created"] < 7 * 86400
            ):
                keep_frames.add(track.frames_dir.name)
            else:
                shutil.rmtree(track.dir, ignore_errors=True)
        for folder in (self.dir / "frames").glob("*"):
            if folder.name not in keep_frames:
                shutil.rmtree(folder, ignore_errors=True)


class Track:
    """One tracked subject. Every fix adds a version, so it can be undone."""

    def __init__(self, project: Project, track_id: str):
        self.project, self.id = project, check_id(track_id)
        self.dir = project.dir / "tracks" / self.id
        self.meta = read_json(self.dir / "track.json")
        if self.meta is None:
            raise NotFound("This tracking result no longer exists.")

    @staticmethod
    def frames_name(first: int, count: int) -> str:
        return f"{first}_{count}"

    @property
    def frames_dir(self) -> Path:
        return self.project.dir / "frames" / self.frames_name(self.meta["first"], self.meta["asked"])

    @property
    def version(self) -> dict:
        return self.meta["versions"][-1]

    def masks_path(self, number: int | None = None) -> Path:
        return self.dir / f"v{number or self.version['number']}.npz"

    def masks(self) -> MaskTrack:
        return load_masks(str(self.masks_path()))

    def boxes(self) -> np.ndarray:
        return np.load(self.masks_path().with_suffix(".boxes.npy"))

    def save(self) -> None:
        write_json(self.dir / "track.json", self.meta)

    def undo(self) -> None:
        if len(self.meta["versions"]) < 2:
            raise EngineError("There is no fix to undo.")
        gone = self.meta["versions"].pop()
        self.save()
        for path in self.dir.glob(f"v{gone['number']}.*"):
            path.unlink(missing_ok=True)


@lru_cache(maxsize=4)
def load_masks(path: str) -> MaskTrack:
    # Version files are never rewritten, so a cached copy cannot go stale.
    return MaskTrack.load(path)
