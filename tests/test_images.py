"""Images and animations in and out. Needs FFmpeg, not a GPU."""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

import engine
from engine.images import frame_rate
from engine.media import read_frames

PLAIN = engine.RefineSettings(close=0, expand=0, feather=0)


def picture(shift=0, size=(161, 121)) -> Image.Image:
    """Odd size on purpose: a red square on a green to blue gradient."""
    width, height = size
    x = np.linspace(0, 255, width)[None, :].repeat(height, 0)
    image = np.stack([np.full_like(x, 40), 255 - x, x], 2).astype(np.uint8)
    image[40:80, 40 + shift:80 + shift] = (230, 30, 30)
    return Image.fromarray(image)


def square(clip, shift=lambda i: 0) -> engine.MaskTrack:
    """The mask that fits picture(shift)."""
    track = engine.MaskTrack(clip.num_frames, clip.height, clip.width)
    for i in range(len(track)):
        mask = np.zeros((clip.height, clip.width), bool)
        mask[40:80, 40 + shift(i):80 + shift(i)] = True
        track[i] = mask
    return track


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def load(self, name):
        kind, suffix, path = engine.import_image(self.dir / name, self.dir)
        info = engine.probe(path)
        return kind, suffix, engine.Clip(info, 0, info.num_frames, *engine.tracking_size(info))

    def test_still_formats_round_trip(self):
        for suffix, allowed in (("png", 0), ("jpg", 4), ("webp", 4)):
            with self.subTest(suffix):
                picture().save(self.dir / f"in.{suffix}", quality=95)
                kind, default, clip = self.load(f"in.{suffix}")
                self.assertEqual((kind, default, clip.num_frames), ("image", suffix, 1))
                out = self.dir / f"out.{suffix}"
                self.assertEqual(engine.export_clip(clip, None, out), (161, 121))
                got = np.asarray(Image.open(out).convert("RGB")).astype(int)
                self.assertLessEqual(np.abs(got - np.asarray(picture())).mean(), allowed)
                self.assertTrue((self.dir / "view.jpg").is_file())

    def test_transparent_stills(self):
        picture().save(self.dir / "in.png")
        _, _, clip = self.load("in.png")
        settings = engine.ExportSettings(PLAIN, transparent=True)
        for suffix in ("png", "webp"):
            out = self.dir / f"clear.{suffix}"
            engine.export_clip(clip, square(clip), out, settings)
            got = np.asarray(Image.open(out).convert("RGBA")).astype(int)
            self.assertEqual((got[60, 60, 3], got[10, 10, 3], got[60, 120, 3]), (255, 0, 0))
            self.assertLess(np.abs(got[60, 60, :3] - (230, 30, 30)).max(), 8)
        self.assertEqual(np.asarray(Image.open(self.dir / "clear.png"))[5, 150].tolist(), [0, 0, 0, 0])
        with self.assertRaisesRegex(engine.EngineError, "JPG files cannot"):
            engine.export_clip(clip, square(clip), self.dir / "no.jpg", settings)

    def test_photo_rotation_transparency_and_profile(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # stored on its side
        picture().save(self.dir / "turned.jpg", exif=exif)
        _, _, clip = self.load("turned.jpg")
        self.assertEqual((clip.info.width, clip.info.height), (121, 161))

        clear = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        clear.paste((200, 0, 0, 255), (0, 0, 32, 64))
        clear.save(self.dir / "clear.png")
        _, _, clip = self.load("clear.png")
        frame = next(read_frames(clip.info))
        self.assertEqual((frame[30, 10].tolist(), frame[30, 50].tolist()), ([0, 0, 200], [255, 255, 255]))

        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        picture().convert("L").save(self.dir / "grey.png")
        picture().save(self.dir / "profile.png", icc_profile=profile)
        for name in ("grey.png", "profile.png"):
            self.assertEqual(self.load(name)[0], "image")

    def test_not_an_image(self):
        (self.dir / "x.png").write_bytes(b"nonsense")
        self.assertIsNone(engine.import_image(self.dir / "x.png", self.dir))
        picture().save(self.dir / "cut.png")
        (self.dir / "cut.png").write_bytes((self.dir / "cut.png").read_bytes()[:200])
        with self.assertRaisesRegex(engine.EngineError, "damaged"):
            engine.import_image(self.dir / "cut.png", self.dir)

    def test_frame_rate(self):
        self.assertEqual(frame_rate([30, 30, 40]), 30)
        self.assertEqual(frame_rate([100, 100]), 10)
        self.assertEqual(frame_rate([100, 1500, 200]), 10)
        self.assertEqual(frame_rate([70, 125]), Fraction(50))

    def test_animations_round_trip(self):
        frames = [picture(i * 6) for i in range(8)]
        for suffix in ("gif", "webp", "png"):
            with self.subTest(suffix):
                # The fourth frame is held for longer.
                frames[0].save(self.dir / f"in.{suffix}", save_all=True, append_images=frames[1:],
                               duration=[100, 100, 100, 300, 100, 100, 100, 100], loop=0, lossless=True)
                kind, default, clip = self.load(f"in.{suffix}")
                self.assertEqual((kind, clip.info.fps, clip.num_frames), ("animation", 10, 10))
                self.assertEqual(default, "gif" if suffix == "gif" else "webp")
                got = [f.astype(int) for f in read_frames(clip.info)]
                for index, source in ((0, 0), (3, 3), (5, 3), (6, 4), (9, 7)):
                    expected = np.asarray(frames[source])[:, :, ::-1]
                    # GIF only has 256 colours.
                    self.assertLess(np.abs(got[index] - expected).mean(), 9 if suffix == "gif" else 1)

        def shift(i):  # which picture each of the ten frames shows
            return 6 * (i if i < 4 else 3 if i < 6 else i - 2)

        for suffix in ("gif", "webp"):
            for clear in (False, True):
                out = self.dir / f"out{clear}.{suffix}"
                engine.export_clip(clip, square(clip, shift), out, engine.ExportSettings(PLAIN, transparent=clear))
                with Image.open(out) as image:
                    self.assertEqual(image.info.get("loop"), 0)
                    total = 0
                    for i in range(image.n_frames):
                        image.seek(i)
                        image.load()
                        total += image.info["duration"]
                    self.assertAlmostEqual(total, 1000, delta=20)
                    last = np.asarray(image.convert("RGBA")).astype(int)
                # Earlier frames must not be left behind, and the subject must be solid.
                self.assertLess(np.abs(last[60, 100, :3] - (230, 30, 30)).max(), 25)
                self.assertEqual(last[60, 100, 3], 255)
                self.assertEqual(last[60, 50, 3], 0 if clear else 255)
                if not clear:
                    self.assertLess(last[60, 50, :3].max(), 25)
        engine.export_clip(clip, None, self.dir / "out.mp4")
        info = engine.probe(self.dir / "out.mp4")
        self.assertEqual((info.width, info.height, info.num_frames), (160, 120, 10))
        self.assertEqual(list(self.dir.glob("*part*")), [])


if __name__ == "__main__":
    unittest.main()
