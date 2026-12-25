# Engine

```python
import engine

info = engine.probe("video.mp4")
clip = engine.extract_frames(info, "work/frames", start=2.0, end=8.0)

tracker = engine.Tracker("tiny")  # or "small", "base_plus"; "tiny_fast" is quicker but rougher
with tracker.open(clip) as session:
    first = engine.FramePrompt(0, points=((640, 400),), labels=(1,))
    session.preview(first)        # mask for one frame
    track = session.track([first])

    # Fix frame 75: exclude something, then redo only the frames around it that change.
    fix = engine.FramePrompt(75, points=((900, 380),), labels=(0,)).correcting(track)
    track, redone = session.retrack(track, [first, fix], frame=75)

engine.find_problems(track)       # frames to check
boxes = engine.crop_boxes(track.boxes(), (clip.width, clip.height), float(info.fps), aspect=9 / 16)
engine.export_clip(clip, track, "out.mp4", boxes=boxes, size=(1080, 1920))
```

- Dots, boxes and mask sizes are in tracking pixels (`clip.width` × `clip.height`, at most 1280 wide).
  Exports use the full-resolution source.
- Long jobs take `on_progress(done, total)` and `should_cancel()`.
- Problems meant for the user are raised as `engine.EngineError`.
- **Threads:** with PyTorch 2.14.1 and Python 3.15 on Windows, PyTorch crashes off the main thread.
  Run tracking on the main thread of its own process.
- **Precision:** the engine tracks a few blank frames in 16-bit and 32-bit and uses the faster one.
  GTX 10 cards and older always get 32-bit. On a GTX 1660 Super 32-bit is about 3x faster, on a
  GTX 1060 about 11x. `STUDIO_PRECISION` (`auto`, `16` or `32`) overrides it.
- Models are read from `checkpoints`, or the folder in `STUDIO_CHECKPOINTS`.
