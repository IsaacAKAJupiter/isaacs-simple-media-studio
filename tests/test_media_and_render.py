"""Everything except the model. Needs FFmpeg, not a GPU."""

import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

import engine
from engine.media import _pick_fps, read_frames
from engine.render import _crop
from tests.sample import make_clip

PLAIN = engine.RefineSettings(close=0, expand=0, feather=0)


def read_video(path) -> list[np.ndarray]:
    return [f.copy() for f in read_frames(engine.probe(path))]


def read_full_frames(clip):
    return read_frames(clip.info, clip.first, clip.num_frames)


def square_track(frames=30, width=320, height=180) -> engine.MaskTrack:
    track = engine.MaskTrack(frames, height, width)
    for i in range(frames):
        mask = np.zeros((height, width), bool)
        mask[60:100, 40 + i * 4:80 + i * 4] = True
        track[i] = mask
    return track


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temp.name)
        cls.video = make_clip(cls.dir / "source.mp4")
        cls.info = engine.probe(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def extract(self, name, **options):
        return engine.extract_frames(self.info, self.dir / name, **options)

    def test_probe(self):
        self.assertEqual((self.info.width, self.info.height), (1280, 720))
        self.assertEqual(self.info.fps, 30)
        self.assertTrue(self.info.has_audio)

    def test_probe_rejects_non_video(self):
        bad = self.dir / "bad.mp4"
        bad.write_text("not a video")
        with self.assertRaises(engine.EngineError):
            engine.probe(bad)
        with self.assertRaises(engine.EngineError):
            engine.probe(self.dir / "missing.mp4")

    def test_rotated_video_reports_displayed_size(self):
        rotated = self.dir / "rotated.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-display_rotation", "90",
                        "-i", str(self.video), "-c", "copy", str(rotated)], check=True)
        info = engine.probe(rotated)
        self.assertEqual((info.width, info.height), (720, 1280))
        clip = engine.extract_frames(info, self.dir / "rotated", 0, 0.2)
        self.assertEqual((clip.width, clip.height), (720, 1280))
        self.assertEqual(next(read_full_frames(clip)).shape, (1280, 720, 3))

    def test_fps_ignores_container_timebase(self):
        self.assertEqual(_pick_fps(Fraction(1000), Fraction(30)), 30)
        self.assertEqual(_pick_fps(Fraction(1000), Fraction(0)), 30)
        self.assertEqual(_pick_fps(Fraction(30000, 1001), Fraction(29)), Fraction(30000, 1001))

    def test_section_frames_line_up_with_full_decode(self):
        clip = self.extract("section", start=0.5, end=1.5, max_width=640)
        self.assertEqual((clip.num_frames, clip.width, clip.height), (30, 640, 360))
        full = list(read_full_frames(clip))
        self.assertEqual(len(full), clip.num_frames)
        smalls = [cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA).astype(int) for f in full]
        for i in (0, 14, 29):
            jpeg = cv2.imread(str(clip.frame_path(i))).astype(int)
            errors = [np.abs(jpeg - s).mean() for s in smalls]
            self.assertEqual(int(np.argmin(errors)), i)

    def test_every_start_frame_is_exact(self):
        # Awkward rate: times never land exactly on a frame.
        path = self.dir / "ntsc.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                        "-i", "color=black:s=64x64:r=30000/1001:d=1", "-vf",
                        "geq=lum='16+N*6':cb=128:cr=128", "-crf", "1", str(path)], check=True)
        info = engine.probe(path)
        whole = [f.mean() for f in read_frames(info)]
        for first in range(0, 28):
            self.assertAlmostEqual(next(read_frames(info, first, 1)).mean(), whole[first], delta=1.5)

    def test_proxy(self):
        self.assertTrue(self.info.browser_ok)
        other = self.dir / "other.mkv"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video), "-c", "copy",
                        str(other)], check=True)
        info = engine.probe(other)
        self.assertFalse(info.browser_ok)
        seen = []
        engine.make_proxy(info, self.dir / "proxy.mp4", lambda *p: seen.append(p))
        proxy = engine.probe(self.dir / "proxy.mp4")
        self.assertTrue(proxy.browser_ok)
        self.assertEqual(proxy.width, 1280)
        # In this MKV the video starts 21 ms late, more than half a frame.
        copy = [f.astype(int) for f in read_frames(proxy)]
        for first in (0, 1, 2, 17, 40):
            exact = next(read_frames(info, first, 1)).astype(int)
            errors = [np.abs(exact - copy[k]).mean() for k in range(max(0, first - 2), first + 3)]
            self.assertAlmostEqual(min(errors), np.abs(exact - copy[first]).mean(), delta=0.3)
        self.assertTrue(seen)

    def test_export_without_masks(self):
        clip = engine.Clip(self.info, 10, 10, *engine.tracking_size(self.info, 640))
        boxes = np.tile([100.0, 50.0, 200.0, 200.0], (10, 1))
        self.assertEqual(engine.export_clip(clip, None, self.dir / "plain.mp4", boxes=boxes), (400, 400))
        got, source = read_video(self.dir / "plain.mp4"), next(read_full_frames(clip))
        self.assertLess(np.abs(got[0].astype(int) - source[100:500, 200:600]).mean(), 5)

    def test_scene_cuts(self):
        path = self.dir / "cuts.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                        "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=1",
                        "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=30",
                        "-f", "lavfi", "-i", "smptebars=s=320x180:r=30:d=1",
                        "-filter_complex", "[1]trim=duration=1,setsar=1[m];[0]setsar=1[a];"
                        "[2]setsar=1[b];[a][m][b]concat=n=3", str(path)], check=True)
        scores = engine.scene_scores(engine.probe(path))
        self.assertEqual(engine.find_cuts(scores), [30, 60])
        self.assertEqual(engine.find_cuts(scores, min_frames=40), [])
        self.assertEqual(engine.find_cuts(engine.scene_scores(self.info)), [])

    def test_bad_sections(self):
        for start, end in ((1.0, 1.0), (1.5, 0.5), (-1, 1), (9, 10)):
            with self.assertRaises(engine.EngineError):
                self.extract("never", start=start, end=end)

    def test_extract_cancel(self):
        with self.assertRaises(engine.Cancelled):
            self.extract("cancelled", should_cancel=lambda: True)

    def test_export_keeps_colour_length_and_audio(self):
        clip = self.extract("colour", start=0.5, end=1.5, max_width=640)
        track = engine.MaskTrack(clip.num_frames, clip.height, clip.width)
        out = self.dir / "colour.mp4"
        size = engine.export_clip(clip, track, out, engine.ExportSettings(PLAIN, bg_opacity=0, crf=8))
        self.assertEqual(size, (1280, 720))
        result = engine.probe(out)
        self.assertTrue(result.has_audio)
        self.assertAlmostEqual(result.duration, 1.0, delta=0.04)
        source, exported = list(read_full_frames(clip)), read_video(out)
        self.assertEqual(len(exported), clip.num_frames)
        for a, b in zip(source, exported):
            drift = np.abs(a.reshape(-1, 3).mean(0) - b.reshape(-1, 3).mean(0))
            self.assertLess(drift.max(), 1.5)
            self.assertLess(np.abs(a.astype(int) - b).mean(), 4)

    def test_export_blacks_out_background_at_full_resolution(self):
        clip = self.extract("black", end=0.5, max_width=640)
        track = engine.MaskTrack(clip.num_frames, clip.height, clip.width)
        mask = np.zeros((clip.height, clip.width), bool)
        mask[100:200, 200:400] = True
        for i in range(len(track)):
            track[i] = mask
        out = self.dir / "black.mp4"
        engine.export_clip(clip, track, out, engine.ExportSettings(PLAIN))
        first, source = read_video(out)[0], next(read_full_frames(clip))
        self.assertLess(first[:180].max(), 12)
        inside = np.s_[210:390, 410:790]
        self.assertLess(np.abs(first[inside].astype(int) - source[inside]).mean(), 6)

    def test_export_crop_size_and_cancel(self):
        clip = self.extract("crop", end=1.0, max_width=320)
        track = square_track()
        boxes = engine.crop_boxes(track.boxes(), (320, 180), 30, pad=5)
        out = self.dir / "crop.mp4"
        self.assertEqual(engine.export_clip(clip, track, out, boxes=boxes), (200, 200))
        vertical = engine.crop_boxes(track.boxes(), (320, 180), 30, aspect=9 / 16)
        self.assertEqual(engine.export_clip(clip, track, out, boxes=vertical, size=(540, 960)), (540, 960))
        before = out.read_bytes()
        with self.assertRaises(engine.Cancelled):
            engine.export_clip(clip, track, out, should_cancel=lambda: True)
        self.assertEqual(out.read_bytes(), before)
        self.assertEqual(list(self.dir.glob("*.part*")), [])

    def test_every_colour_label_can_be_exported(self):
        for matrix in ("bt470bg", "bt2020nc", "smpte170m", "bt709"):
            path = self.dir / f"{matrix}.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video), "-frames:v", "3",
                            "-vf", "scale=320:180", "-colorspace", matrix, "-an", str(path)], check=True)
            info = engine.probe(path)
            self.assertEqual(info.color_matrix, matrix)
            clip = engine.Clip(info, 0, info.num_frames, 320, 180)
            engine.export_clip(clip, None, self.dir / f"{matrix}_out.mp4")

    def test_export_reports_ffmpeg_errors(self):
        clip = self.extract("fail", end=0.5, max_width=320)
        track = square_track(clip.num_frames)
        with self.assertRaisesRegex(engine.EngineError, "save the result"):
            engine.export_clip(clip, track, self.dir / "no_such_folder" / "x.mp4")
        with self.assertRaisesRegex(engine.EngineError, "different clip"):
            engine.export_clip(clip, square_track(3), self.dir / "x.mp4")


class MaskTests(unittest.TestCase):
    def test_round_trip_with_odd_width(self):
        rng = np.random.default_rng(0)
        masks = rng.random((3, 11, 21)) > 0.5
        track = engine.MaskTrack(3, 11, 21)
        for i, mask in enumerate(masks):
            track[i] = mask
        with tempfile.TemporaryDirectory() as folder:
            track.save(Path(folder) / "m.npz")
            loaded = engine.MaskTrack.load(Path(folder) / "m.npz")
        for i, mask in enumerate(masks):
            np.testing.assert_array_equal(loaded[i], mask)
        self.assertEqual(loaded.areas().tolist(), masks.sum((1, 2)).tolist())

    def test_box_ignores_specks(self):
        track = engine.MaskTrack(2, 100, 100)
        mask = np.zeros((100, 100), bool)
        mask[20:60, 30:70] = True
        mask[95, 95] = True
        track[0] = mask
        self.assertEqual(track.boxes()[0].tolist(), [30, 20, 70, 60])
        self.assertTrue(np.isnan(track.boxes()[1]).all())

    def test_problems(self):
        track = square_track()
        self.assertEqual(engine.find_problems(track), [])
        empty = np.zeros((180, 320), bool)
        track[10] = track[11] = empty
        big = empty.copy()
        big[20:160, 20:300] = True
        track[20] = big
        found = [(p.start, p.end, p.kind) for p in engine.find_problems(track)]
        self.assertEqual(found, [(10, 11, "missing"), (20, 21, "jump")])


class CropTests(unittest.TestCase):
    def test_fixed_box_contains_subject_and_stays_in_frame(self):
        track = square_track()
        track[12] = np.zeros((180, 320), bool)
        for options in ({}, {"aspect": 9 / 16}, {"aspect": 16 / 9}, {"fixed_size": False}):
            subject = track.boxes()
            boxes = engine.crop_boxes(subject, (320, 180), 30, pad=10, **options)
            seen = ~np.isnan(subject[:, 0])
            low, high = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
            self.assertTrue((low[seen] <= subject[seen, :2] + 1e-6).all(), options)
            self.assertTrue((high[seen] >= subject[seen, 2:] - 1e-6).all(), options)
            self.assertTrue((low >= -1e-6).all() and (high <= np.array([320, 180]) + 1e-6).all())
            if "aspect" in options:
                np.testing.assert_allclose(boxes[:, 2] / boxes[:, 3], options["aspect"])

    def test_no_subject(self):
        with self.assertRaises(engine.EngineError):
            engine.crop_boxes(engine.MaskTrack(3, 10, 10).boxes(), (10, 10), 30)

    def test_adjustments_and_keyframes(self):
        base = np.tile([100.0, 50.0, 60.0, 40.0], (11, 1))
        self.assertIs(engine.adjust_boxes(base, [], (320, 180)), base)
        moved = engine.adjust_boxes(base, [(0, 0, 0, 1, 1), (10, 20, 0, 2, 1)], (320, 180))
        self.assertEqual(moved[0].tolist(), [100, 50, 60, 40])
        self.assertEqual(moved[10].tolist(), [90, 50, 120, 40])
        self.assertEqual(moved[5].tolist(), [95, 50, 90, 40])
        path = engine.keyframe_boxes([(10, 300, 0, 80, 80), (0, 0, 0, 40, 40)], 11, (320, 180), aspect=1)
        self.assertEqual(path[0].tolist(), [0, 0, 40, 40])
        self.assertEqual(path[10].tolist(), [240, 0, 80, 80])

    def test_shapes(self):
        boxes = np.array([[10.0, 20.0, 40.0, 30.0]])
        full = 40 * 30
        for kind, share in (("rect", 1), ("rounded", 0.98), ("oval", np.pi / 4)):
            mask = engine.ShapeTrack(boxes, (100, 80), kind)[0]
            self.assertAlmostEqual(mask.sum() / full, share, delta=0.06)
            self.assertEqual((mask[:, :9].any(), mask[35, 30]), (False, True))
        half = engine.ShapeTrack(boxes, (100, 80), "trace", [(0, 0), (1, 0), (0, 1)])[0]
        self.assertAlmostEqual(half.sum() / full, 0.5, delta=0.06)
        with self.assertRaises(engine.EngineError):
            engine.ShapeTrack(boxes, (100, 80), "trace", [])

    def test_crop_pixels(self):
        image = np.arange(100 * 120, dtype=np.uint16).reshape(100, 120).astype(np.uint8)
        np.testing.assert_array_equal(_crop(image, (10, 20, 40, 30), 40, 30), image[20:50, 10:50])
        bars = _crop(np.full((100, 100), 200, np.uint8), (0, 0, 100, 100), 200, 100)
        self.assertEqual((bars[50, 10], bars[50, 100], bars[50, 190]), (0, 200, 0))


if __name__ == "__main__":
    unittest.main()
