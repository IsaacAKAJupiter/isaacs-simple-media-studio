"""Tracking with the real tiny model on a synthetic clip. Slow without a GPU."""

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import engine
from tests.sample import figure_masks, make_clip

SECONDS = 2.0


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


class TrackerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        folder = Path(cls.temp.name)
        info = engine.probe(make_clip(folder / "clip.mp4", 640, 360, SECONDS, fps=15, audio=False))
        cls.clip = engine.extract_frames(info, folder / "frames")
        cls.tracker = engine.Tracker("tiny")
        cls.session = cls.tracker.open(cls.clip)

    @classmethod
    def tearDownClass(cls):
        cls.session.close()
        cls.tracker.close()
        cls.temp.cleanup()

    def truth(self, frame, figure=1):
        """The front figure (1) is always fully visible; the back one (0) is not."""
        back, front = (m > 127 for m in figure_masks(frame / 15, SECONDS, 640, 360))
        return front if figure else back & ~front

    def prompt(self, frame, figure=1):
        mask = self.truth(frame, figure)
        ys, xs = np.nonzero(mask)
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        return engine.FramePrompt(frame, box=box)

    def test_track_forward_and_backward(self):
        progress = []
        track = self.session.track([self.prompt(10)], lambda *p: progress.append(p))
        scores = [iou(track[i], self.truth(i)) for i in range(len(track))]
        self.assertGreater(min(scores), 0.8, scores)
        self.assertEqual(progress[-1], (len(track), len(track)))

    def test_preview_with_dot(self):
        body = self.truth(0)
        ys, xs = np.nonzero(body)
        dot = engine.FramePrompt(0, points=((float(xs.mean()), float(ys.mean())),), labels=(1,))
        self.assertGreater(iou(self.session.preview(dot), body), 0.5)

    def test_exclude_dot_corrects_existing_mask(self):
        # A mask that wrongly includes both figures, fixed with one exclude dot.
        both = self.truth(0) | self.truth(0, 0)
        track = engine.MaskTrack(self.clip.num_frames, self.clip.height, self.clip.width)
        track[0] = both
        ys, xs = np.nonzero(self.truth(0, 0))
        dot = engine.FramePrompt(0, points=((float(xs.mean()), float(ys.mean())),), labels=(0,))
        with self.assertRaises(engine.EngineError):
            self.session.preview(dot)
        fixed = self.session.preview(dot.correcting(track))
        self.assertGreater(iou(fixed, self.truth(0)), 0.8)

    def test_exclude_dot_trims_attached_spill(self):
        body = self.truth(0)
        ys, xs = np.nonzero(body)
        x, y = int(xs.mean()), int(ys.mean())
        spilled = body.copy()
        spilled[y - 20:y + 30, x + 20:x + 140] = True
        dot = engine.FramePrompt(0, points=((x + 110.0, y + 5.0),), labels=(0,), prior=spilled)
        self.assertGreater(iou(self.session.preview(dot), body), 0.8)

    def test_retrack_replaces_bad_stretch_and_stops_early(self):
        first = self.prompt(0)
        good = self.session.track([first])
        broken = good.copy()
        for i in range(12, 16):
            broken[i] = np.zeros((self.clip.height, self.clip.width), bool)
        fixed, (start, end) = self.session.retrack(broken, [first, self.prompt(14)], 14)
        self.assertLessEqual(start, 12)
        self.assertGreaterEqual(end, 15)
        scores = [iou(fixed[i], self.truth(i)) for i in range(len(fixed))]
        self.assertGreater(min(scores), 0.8, scores)

    def test_cancel_then_reuse(self):
        with self.assertRaises(engine.Cancelled):
            self.session.track([self.prompt(0)], should_cancel=lambda: True)
        self.assertGreater(iou(self.session.preview(self.prompt(3)), self.truth(3)), 0.8)

    def test_background_thread_works_or_is_refused(self):
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.session.track, [self.prompt(0)])
            if sys.platform == "win32" and sys.version_info >= (3, 15):
                with self.assertRaisesRegex(engine.EngineError, "main thread"):
                    job.result()
            else:
                self.assertGreater(iou(job.result()[20], self.truth(20)), 0.8)

    def test_fast_mode_tracks_and_fixes(self):
        tracker = engine.Tracker("tiny" + engine.FAST)
        self.addCleanup(tracker.close)
        with tracker.open(self.clip) as session:
            track = session.track([self.prompt(10)])
            scores = [iou(track[i], self.truth(i)) for i in range(len(track))]
            self.assertGreater(min(scores), 0.8, scores)
            fix = self.prompt(14).correcting(track)
            fixed, _ = session.retrack(track, [self.prompt(10), fix], 14)
            self.assertGreater(iou(fixed[14], self.truth(14)), 0.8)

    def test_precision_setting(self):
        for value, half in (("16", True), ("32", False), ("auto", None), ("", None)):
            with patch.dict("os.environ", STUDIO_PRECISION=value):
                self.assertEqual(engine.tracker._chosen_precision(), half)
        with patch.dict("os.environ", STUDIO_PRECISION="8"), self.assertRaises(engine.EngineError):
            engine.Tracker("tiny")

    def test_old_cards_use_32_bit(self):
        with patch("torch.cuda.get_device_capability", return_value=(6, 1)):
            self.assertFalse(self.tracker._half_is_faster())

    def test_bad_prompts(self):
        dot = ((5.0, 5.0),)
        for prompts in (
            [],
            [engine.FramePrompt(0)],
            [engine.FramePrompt(0, dot, (0,))],
            [engine.FramePrompt(0, dot, ())],
            [engine.FramePrompt(999, dot, (1,))],
            [engine.FramePrompt(0, dot, (1,)), engine.FramePrompt(0, dot, (1,))],
        ):
            with self.assertRaises(engine.EngineError):
                self.session.track(prompts)


if __name__ == "__main__":
    unittest.main()
