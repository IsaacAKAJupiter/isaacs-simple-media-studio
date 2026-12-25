"""The web server: files in, jobs out. All video work happens in engine/."""

from __future__ import annotations

import gzip
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

import engine
from engine import EngineError, RefineSettings

from .jobs import Job, Jobs
from .sections import Marks, Section, resolve
from .store import DATA, NotFound, Project, Track, info_to_json, new_id, write_json
from .worker import Worker

STATIC = Path(__file__).resolve().parent / "static"
HOSTS = ["localhost", "127.0.0.1"]
HOSTS += [host.strip() for host in os.environ.get("STUDIO_HOSTS", "").split(",") if host.strip()]
UNLOAD_MINUTES = float(os.environ.get("STUDIO_UNLOAD_MINUTES") or 2)  # 0 keeps the model loaded
MAX_FRAMES = 18_000  # ten minutes at 30 fps, per tracked section

jobs = Jobs()
worker = Worker()


@asynccontextmanager
async def _lifespan(_):
    (DATA / "projects").mkdir(parents=True, exist_ok=True)
    worker.unload_when_idle(UNLOAD_MINUTES)
    yield
    worker.stop()


def _from_our_page(request: Request) -> None:
    """Other websites cannot send this header here, so they cannot change anything."""
    if request.method not in ("GET", "HEAD") and request.headers.get("x-studio") != "1":
        raise HTTPException(403, "Missing X-Studio header.")


app = FastAPI(title="Isaac's Simple Media Studio", lifespan=_lifespan, dependencies=[Depends(_from_our_page)])
# Refuses other host names, so a website cannot reach this server by pointing its name here.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)


@app.exception_handler(EngineError)
async def _engine_error(_, error: EngineError):
    return JSONResponse({"detail": str(error)}, 404 if isinstance(error, NotFound) else 400)


# --- Projects ----------------------------------------------------------------------------


@app.get("/api/models")
def models() -> list[str]:
    return [name for name, (file, _) in engine.MODELS.items() if (engine.CHECKPOINTS / file).is_file()]


@app.get("/api/loaded")
def model_loaded() -> bool:
    return worker.running


@app.post("/api/unload")
def unload_model() -> None:
    """Ending the tracking process gives back all its graphics memory. It restarts when needed."""
    if not worker.lock.acquire(timeout=0.5):
        raise HTTPException(409, "The model is in use. Wait for tracking to finish, or cancel it.")
    try:
        worker.stop()
    finally:
        worker.lock.release()


@app.get("/api/projects")
def list_projects() -> list[dict]:
    found = [Project(p.parent.name).summary() for p in (DATA / "projects").glob("*/project.json")]
    return sorted(found, key=lambda p: -p["created"])


@app.put("/api/projects")
async def upload(request: Request, name: str) -> dict:
    size = int(request.headers.get("content-length") or 0)
    if size and size * 1.2 > shutil.disk_usage(DATA).free:
        raise EngineError("There is not enough disk space for this file.")
    suffix = Path(name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".upload"
    folder = DATA / "projects" / new_id()
    folder.mkdir(parents=True)
    try:
        with open(folder / f"source{suffix}", "wb") as f:
            async for chunk in request.stream():
                await run_in_threadpool(f.write, chunk)
        title = Path(name).stem[:120] or "Untitled"
        project = await run_in_threadpool(Project.create, title, folder / f"source{suffix}")
    except BaseException:  # including the browser going away mid-upload
        shutil.rmtree(folder, ignore_errors=True)
        raise
    _ensure_proxy(project)
    return project.details()


def _ensure_proxy(project: Project) -> None:
    if project.view or jobs.active(project.id):
        return

    def run(job: Job) -> None:
        job.message = "Preparing for the browser"
        engine.make_proxy(project.info, project.dir / "proxy.mp4", job.progress, job.cancel.is_set)

    jobs.add("cpu", Job(project.id, "proxy", "Prepare video", run))


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    project = Project(project_id)
    _ensure_proxy(project)
    if not jobs.active(project_id):
        project.tidy()
    return project.details()


class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@app.patch("/api/projects/{project_id}")
def rename_project(project_id: str, body: Rename) -> None:
    Project(project_id).rename(body.name)


@app.put("/api/projects/{project_id}/state")
def save_state(project_id: str, state: dict) -> None:
    write_json(Project(project_id).dir / "state.json", state)


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> None:
    project = Project(project_id)
    if jobs.active(project_id):
        raise EngineError("Wait for this project's jobs to finish, or cancel them, before deleting it.")
    project.delete()


@app.get("/api/projects/{project_id}/view")
def get_view(project_id: str) -> FileResponse:
    path = Project(project_id).view
    if path is None:
        raise NotFound("This video is still being prepared.")
    return FileResponse(path)


# --- Tracking ----------------------------------------------------------------------------


class PreviewRequest(BaseModel):
    frame: int = Field(ge=0)
    marks: Marks
    model: str = "tiny"
    track: str | None = None


class TrackRequest(BaseModel):
    section: str = Field(max_length=40)
    name: str = Field("Section", max_length=120)
    first: int = Field(ge=0)
    count: int = Field(ge=1)
    marks: dict[int, Marks]
    model: str = "tiny"


class FixRequest(BaseModel):
    marks: dict[int, Marks]


def _clip_args(project: Project, first: int, count: int, folder: Path) -> dict:
    return {
        "info": info_to_json(project.info), "project_dir": str(project.dir),
        "first": first, "count": count, "frames_dir": str(folder),
    }


def _to_tracking(project: Project) -> tuple[float, float]:
    info = project.info
    width, height = engine.tracking_size(info)
    return width / info.width, height / info.height


def _prior(track: Track, frame: int) -> list | None:
    """The mask that marks on this frame correct: [masks file, frame], or None on a starting frame."""
    for prompt in track.version["prompts"]:
        if prompt["frame"] == frame:
            return prompt["prior"]
    return [track.masks_path().name, frame]


@app.post("/api/projects/{project_id}/preview")
def preview(project_id: str, body: PreviewRequest) -> Response:
    project = Project(project_id)
    if body.frame >= project.info.num_frames:
        raise EngineError("That frame is past the end of the video.")
    prior, track_dir = None, None
    if body.track:
        track = Track(project, body.track)
        local = body.frame - track.meta["first"]
        if 0 <= local < track.meta["frames"]:
            prior, track_dir = _prior(track, local), str(track.dir)
    folder = project.dir / "frames" / f"preview_{body.frame}"
    args = {
        **_clip_args(project, body.frame, 1, folder), "model": body.model,
        "prompt": body.marks.prompt(0, _to_tracking(project), prior), "track_dir": track_dir,
    }
    if not worker.lock.acquire(timeout=0.5):
        raise HTTPException(409, "Previews pause while tracking runs.")
    try:
        return Response(worker.call("preview", args), media_type="image/png")
    finally:
        worker.lock.release()


@app.post("/api/projects/{project_id}/tracks")
def start_track(project_id: str, body: TrackRequest) -> dict:
    project = Project(project_id)
    info = project.info
    count = min(body.count, info.num_frames - body.first)
    if not 1 <= count <= MAX_FRAMES:
        limit = round(MAX_FRAMES / float(info.fps) / 60)
        raise EngineError(f"Sections must be shorter than {limit} minutes to track. Split this one.")
    scale = _to_tracking(project)
    prompts = [
        m.prompt(f - body.first, scale) for f, m in sorted(body.marks.items())
        if 0 <= f - body.first < count and (m.points or m.box)
    ]
    if not any(p["box"] or any(q[2] == 1 for q in p["points"]) for p in prompts):
        raise EngineError("Click the subject in this section first.")
    # A frame with only exclude dots cannot start a track.
    prompts = [p for p in prompts if p["box"] or any(q[2] == 1 for q in p["points"])]

    def run(job: Job) -> dict:
        track_id = new_id()
        folder = project.dir / "tracks" / track_id
        args = {
            **_clip_args(project, body.first, count,
                         project.dir / "frames" / Track.frames_name(body.first, count)),
            "model": body.model, "prompts": prompts, "output": str(folder / "v1.npz"),
        }
        try:
            with worker.lock:
                result = worker.call("track", args, job.progress, job.cancel.is_set)
            write_json(folder / "track.json", {
                "id": track_id, "section": body.section, "model": body.model, "created": job.started,
                "first": body.first, "asked": count, "frames": result["frames"],
                "width": result["width"], "height": result["height"],
                "versions": [{
                    "number": 1, "prompts": prompts, "problems": result["problems"],
                    "marks": {f: m.model_dump() for f, m in body.marks.items()},
                }],
            })
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return Track(project, track_id).meta

    return jobs.add("gpu", Job(project.id, "track", f"Track {body.name}", run, body.section)).view()


@app.post("/api/projects/{project_id}/tracks/{track_id}/fix")
def fix_track(project_id: str, track_id: str, body: FixRequest) -> dict:
    project = Project(project_id)
    track = Track(project, track_id)
    first, frames = track.meta["first"], track.meta["frames"]
    scale = _to_tracking(project)
    marks = {f: m for f, m in body.marks.items() if (m.points or m.box) and 0 <= f - first < frames}
    if not marks:
        raise EngineError("Add a dot on a frame that needs fixing first.")

    def run(job: Job) -> dict:
        track = Track(project, track_id)  # another fix may have finished while this one waited
        number = track.version["number"] + 1
        prompts = {p["frame"]: p for p in track.version["prompts"]}
        for frame, mark in marks.items():
            prompts[frame - first] = mark.prompt(frame - first, scale, _prior(track, frame - first))
        args = {
            **_clip_args(project, first, track.meta["asked"], track.frames_dir),
            "model": track.meta["model"], "prompts": list(prompts.values()),
            "frames": sorted(f - first for f in marks), "masks": str(track.masks_path()),
            "output": str(track.masks_path(number)), "track_dir": str(track.dir),
        }
        with worker.lock:
            result = worker.call("fix", args, job.progress, job.cancel.is_set)
        track.meta["versions"].append({
            "number": number, "prompts": list(prompts.values()), "problems": result["problems"],
            "redone": result["redone"],
            "marks": {**track.version["marks"], **{str(f): m.model_dump() for f, m in marks.items()}},
        })
        track.save()
        return track.meta

    return jobs.add("gpu", Job(project.id, "fix", "Fix tracking", run, track.meta["section"])).view()


@app.post("/api/projects/{project_id}/tracks/{track_id}/undo")
def undo_fix(project_id: str, track_id: str) -> dict:
    if jobs.active(project_id):
        raise EngineError("Wait for the running job to finish first.")
    track = Track(Project(project_id), track_id)
    track.undo()
    return track.meta


@app.get("/api/projects/{project_id}/tracks/{track_id}/masks")
def get_masks(project_id: str, track_id: str, close: int = 0, expand: int = 0) -> Response:
    """All masks, cleaned up and packed one bit per pixel, for smooth playback in the browser."""
    masks = Track(Project(project_id), track_id).masks()
    close, expand = min(max(close, 0), 60), min(max(expand, 0), 100)
    # Half size is plenty for a preview; long sections go smaller to stay near 60 MB.
    width = min(640, masks.width)
    limit = 60e6 * 8 / len(masks) * masks.width / masks.height
    width = max(160, int(min(width, limit**0.5))) // 8 * 8
    height = max(2, round(masks.height * width / masks.width))
    settings = RefineSettings(close, expand, 0)
    packed = [
        np.packbits(cv2.resize(
            engine.refine(masks[i], settings), (width, height), interpolation=cv2.INTER_AREA) > 127)
        for i in range(len(masks))
    ]
    body = gzip.compress(np.concatenate(packed).tobytes(), 3)
    return Response(body, media_type="application/octet-stream", headers={
        "Content-Encoding": "gzip", "X-Mask-Size": f"{width},{height},{len(masks)}",
    })


# --- Framing, scenes and export ----------------------------------------------------------


@app.post("/api/projects/{project_id}/boxes")
def get_boxes(project_id: str, section: Section) -> dict:
    """Where the crop goes on every frame, in source pixels."""
    result = resolve(Project(project_id), section, with_masks=False)

    def rows(boxes):
        return None if boxes is None else np.round(boxes * result.scale, 1).tolist()

    return {"boxes": rows(result.boxes), "shape": rows(result.shape_boxes), "size": result.output_size}


@app.post("/api/projects/{project_id}/scenes")
def scan_scenes(project_id: str) -> dict:
    project = Project(project_id)

    def run(job: Job) -> None:
        job.message = "Looking for cuts"
        scores = engine.scene_scores(project.info, job.progress, job.cancel.is_set)
        np.save(project.dir / "scenes.npy", scores)

    return jobs.add("cpu", Job(project.id, "scenes", "Find scene cuts", run)).view()


@app.get("/api/projects/{project_id}/scenes")
def get_scenes(project_id: str, sensitivity: float = 50, seconds: float = 0.5) -> list[int]:
    project = Project(project_id)
    path = project.dir / "scenes.npy"
    if not path.is_file():
        raise NotFound("Scan for cuts first.")
    return engine.find_cuts(np.load(path), sensitivity, max(1, round(seconds * project.info.fps)))


@app.post("/api/projects/{project_id}/exports")
def start_export(project_id: str, section: Section) -> dict:
    project = Project(project_id)
    resolve(project, section)  # report problems now, not when the job starts
    if section.transparent and f".{section.format}" not in engine.render.TRANSPARENT:
        raise EngineError(f"{section.format.upper()} files cannot have a transparent background.")

    def run(job: Job) -> dict:
        job.message = "Exporting"
        plan = resolve(project, section)
        title = project.meta["name"] + ("" if project.kind == "image" else f"_{section.name}")
        folder = project.dir / "exports"
        folder.mkdir(exist_ok=True)
        temp = folder / f"{job.id}.part{plan.suffix}"
        try:
            width, height = engine.export_clip(
                plan.clip, plan.masks, temp, plan.settings, plan.boxes, plan.size,
                job.progress, job.cancel.is_set,
            )
            stem = re.sub(r"[^\w-]+", "_", title).strip("_")[:80]
            name, number = f"{stem}_{width}x{height}{plan.suffix}", 2
            while (folder / name).exists():
                name, number = f"{stem}_{width}x{height}_{number}{plan.suffix}", number + 1
            os.replace(temp, folder / name)
        finally:
            temp.unlink(missing_ok=True)
        return {"name": name}

    return jobs.add("cpu", Job(project.id, "export", f"Export {section.name}", run, section.id)).view()


@app.get("/api/projects/{project_id}/exports")
def list_exports(project_id: str) -> list[dict]:
    return Project(project_id).exports()


@app.get("/api/projects/{project_id}/exports/{name}")
def download_export(project_id: str, name: str, play: bool = False) -> FileResponse:
    path = Project(project_id).export_path(name)
    return FileResponse(path, filename=name, content_disposition_type="inline" if play else "attachment")


@app.delete("/api/projects/{project_id}/exports/{name}")
def delete_export(project_id: str, name: str) -> None:
    Project(project_id).export_path(name).unlink()


# --- Jobs and the page itself ------------------------------------------------------------


@app.get("/api/projects/{project_id}/jobs")
def list_jobs(project_id: str) -> list[dict]:
    return jobs.list(project_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> None:
    jobs.cancel(job_id)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


STATIC.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
