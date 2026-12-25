"""The whole server over HTTP, including a real tracking run with the tiny model."""

import gzip
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

import engine
from engine import EngineError
from server.worker import Worker
from tests.sample import figure_masks, make_clip

STUDIO = Path(__file__).resolve().parents[1]


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.dir = Path(cls.temp.name)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "STUDIO_DATA": str(cls.dir / "data"), "STUDIO_PORT": str(port),
               "STUDIO_HOSTS": " studio.example, 10.0.0.5"}
        cls.log = open(cls.dir / "server.log", "w+")
        cls.server = subprocess.Popen(
            [sys.executable, "-W", "ignore", "-m", "server"], cwd=STUDIO, env=env,
            stdout=cls.log, stderr=cls.log,
        )
        for _ in range(100):
            try:
                cls.call("GET", "/api/models")
                break
            except OSError:
                time.sleep(0.2)
        cls.video = make_clip(cls.dir / "My clip.mp4", 640, 360, 2.0, fps=15)
        cls.project = cls.upload(cls.video)

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait()
        cls.log.seek(0)
        output = cls.log.read()
        cls.log.close()
        cls.temp.cleanup()
        # Python on Windows logs this when a client hangs up early. It is harmless.
        output = re.sub(
            r"Exception in callback _ProactorBasePipeTransport\._call_connection_lost\(\)\n"
            r"handle: .*\nTraceback .*\n(?:  .*\n)+ConnectionResetError: .*\n", "", output)
        if "Traceback" in output:
            raise AssertionError(f"The server logged errors:\n{output}")

    @classmethod
    def raw(cls, method, path, body=None, headers=None):
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        request = urllib.request.Request(cls.url + path, data, method=method, headers={
            "X-Studio": "1", "Content-Type": "application/json", **(headers or {}),
        })
        return urllib.request.urlopen(request, timeout=60)

    @classmethod
    def call(cls, method, path, body=None):
        with cls.raw(method, path, body) as response:
            return json.loads(response.read())

    @classmethod
    def upload(cls, path):
        return cls.call("PUT", f"/api/projects?name={path.name.replace(' ', '%20')}", path.read_bytes())

    def api(self, method, path, body=None):
        return self.call(method, f"/api/projects/{self.project['id']}{path}", body)

    def finish(self, job, expect="done", base=None):
        base = base or f"/api/projects/{self.project['id']}"
        for _ in range(900):
            now = next(j for j in self.call("GET", base + "/jobs") if j["id"] == job["id"])
            if now["status"] not in ("queued", "running"):
                self.assertEqual(now["status"], expect, now)
                return now
            time.sleep(0.1)
        self.fail("Job took too long")

    def refused(self, code, method, path, body=None, headers=None):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.raw(method, path, body, headers)
        self.assertEqual(caught.exception.code, code)
        text = caught.exception.read()
        caught.exception.close()
        return text.decode()

    def subject_marks(self, frame):
        ys, xs = np.nonzero(figure_masks(frame / 15, 2.0, 640, 360)[1] > 127)
        box = [float(v) for v in (xs.min(), ys.min(), xs.max(), ys.max())]
        return {str(frame): {"points": [], "box": box}}

    def section(self, **options):
        return {"id": "s1", "name": "Part 1", "first": 5, "count": 20, **options}

    def test_upload_and_video(self):
        self.assertEqual((self.project["name"], self.project["frames"]), ("My clip", 30))
        self.assertTrue(self.project["ready"])
        base = f"/api/projects/{self.project['id']}"
        with self.raw("GET", base + "/view", headers={"Range": "bytes=0-99"}) as response:
            self.assertEqual((response.status, len(response.read())), (206, 100))
        self.api("PUT", "/state", {"sections": [{"id": "s1"}]})
        self.assertEqual(self.api("GET", "")["state"], {"sections": [{"id": "s1"}]})

    def test_bad_uploads_leave_nothing_behind(self):
        before = len(self.call("GET", "/api/projects"))
        self.assertIn("could not be read", self.refused(400, "PUT", "/api/projects?name=x.mp4", b"nonsense"))
        self.assertEqual(len(self.call("GET", "/api/projects")), before)

    def test_other_sites_are_refused(self):
        self.refused(403, "PUT", "/api/projects?name=x.mp4", b"", {"X-Studio": ""})
        self.refused(400, "GET", "/api/projects", None, {"Host": "evil.example"})
        for host in ("studio.example", "10.0.0.5:8420", "localhost"):
            self.raw("GET", "/api/projects", None, {"Host": host}).close()
        self.refused(404, "GET", "/api/projects/..%2f..%2fx")
        self.refused(404, "GET", "/api/projects/not-an-id")
        self.refused(404, "GET", f"/api/projects/{self.project['id']}/exports/..%5cproject.json")

    def test_mkv_gets_a_browser_copy(self):
        path = self.dir / "other.mkv"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video), "-c", "copy",
                        str(path)], check=True)
        project = self.upload(path)
        self.assertFalse(project["ready"])
        for _ in range(100):
            if self.call("GET", f"/api/projects/{project['id']}")["ready"]:
                break
            time.sleep(0.1)
        with self.raw("GET", f"/api/projects/{project['id']}/view") as response:
            self.assertEqual(response.headers["content-type"], "video/mp4")
        time.sleep(0.3)
        self.raw("DELETE", f"/api/projects/{project['id']}").close()
        self.refused(404, "GET", f"/api/projects/{project['id']}")

    def test_image_from_click_to_cutout(self):
        source = self.dir / "Photo.jpg"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video), "-frames:v", "1",
                        "-q:v", "2", str(source)], check=True)
        project = self.upload(source)
        self.assertEqual((project["kind"], project["format"], project["frames"]), ("image", "jpg", 1))
        self.assertTrue(project["ready"])
        base = f"/api/projects/{project['id']}"
        with self.raw("GET", base + "/view") as response:
            self.assertEqual(response.headers["content-type"], "image/jpeg")
        track = self.finish(self.call("POST", base + "/tracks", {
            "section": "s1", "first": 0, "count": 1, "marks": self.subject_marks(0)}), base=base)["result"]
        section = {"id": "s1", "first": 0, "count": 1, "track": track["id"], "format": "png", "transparent": True}
        name = self.finish(self.call("POST", base + "/exports", section), base=base)["result"]["name"]
        size = self.call("POST", base + "/boxes", section)["size"]
        self.assertEqual(name, f"Photo_{size[0]}x{size[1]}.png")
        with self.raw("GET", f"{base}/exports/{name}") as response:
            (self.dir / "cut.png").write_bytes(response.read())
        with Image.open(self.dir / "cut.png") as image:
            alpha = np.asarray(image)[:, :, 3]
        self.assertEqual(image.size, tuple(size))
        self.assertEqual(alpha[0, 0], 0)
        self.assertTrue(0.2 < (alpha == 255).mean() < 0.9)
        self.assertIn("cannot be saved as MP4", self.refused(
            400, "POST", base + "/exports", {**section, "format": "mp4"}))
        self.assertIn("cannot have a transparent", self.refused(
            400, "POST", base + "/exports", {**section, "format": "jpg"}))

    def test_gif_in_and_out(self):
        source = self.dir / "Loop.gif"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.video), "-t", "1",
                        "-vf", "fps=10,scale=320:-1", str(source)], check=True)
        project = self.upload(source)
        self.assertEqual((project["kind"], project["format"], project["frames"]), ("animation", "gif", 10))
        base = f"/api/projects/{project['id']}"
        section = {"id": "s1", "first": 2, "count": 6, "mask": "oval", "format": "gif", "transparent": True}
        name = self.finish(self.call("POST", base + "/exports", section), base=base)["result"]["name"]
        self.assertEqual(name, "Loop_Section_320x180.gif")

    def test_scenes(self):
        self.finish(self.api("POST", "/scenes"))
        self.assertEqual(self.api("GET", "/scenes?sensitivity=50"), [])

    def test_manual_crop_and_shapes_without_tracking(self):
        self.assertIn("Track the subject", self.refused(
            400, "POST", f"/api/projects/{self.project['id']}/exports", self.section()))
        section = self.section(mask="oval", size="9:16", keys=[[5, 100, 50, 100, 200], [20, 300, 50, 100, 200]])
        found = self.api("POST", "/boxes", section)
        self.assertEqual((len(found["boxes"]), found["size"]), (20, [1080, 1920]))
        self.assertLess(found["boxes"][0][0], found["boxes"][15][0])
        name = self.finish(self.api("POST", "/exports", section))["result"]["name"]
        self.assertEqual(name, "My_clip_Part_1_1080x1920.mp4")
        with self.raw("GET", f"/api/projects/{self.project['id']}/exports/{name}") as response:
            (self.dir / "out.mp4").write_bytes(response.read())
        info = engine.probe(self.dir / "out.mp4")
        self.assertEqual((info.width, info.height, info.num_frames, info.has_audio), (1080, 1920, 20, True))
        self.raw("DELETE", f"/api/projects/{self.project['id']}/exports/{name}").close()

    def test_track_fix_undo_and_export(self):
        base = f"/api/projects/{self.project['id']}"
        with self.raw("POST", base + "/preview", {"frame": 5, "marks": self.subject_marks(5)["5"]}) as r:
            self.assertEqual(r.read(4), b"\x89PNG")
        request = {"section": "s1", "name": "Part 1", "first": 5, "count": 20, "marks": self.subject_marks(5)}
        self.assertIn("Click the subject", self.refused(400, "POST", base + "/tracks", {**request, "marks": {}}))
        track = self.finish(self.api("POST", "/tracks", request))["result"]
        self.assertEqual((track["frames"], track["first"]), (20, 5))

        with self.raw("GET", f"{base}/tracks/{track['id']}/masks?expand=0") as response:
            w, h, n = map(int, response.headers["x-mask-size"].split(","))
            bits = np.frombuffer(gzip.decompress(response.read()), np.uint8)
        self.assertEqual((w, h, n), (640, 360, 20))
        masks = np.unpackbits(bits).reshape(n, h, w).astype(bool)
        for i in (0, 10, 19):
            truth = figure_masks((i + 5) / 15, 2.0, 640, 360)[1] > 127
            overlap = (masks[i] & truth).sum() / (masks[i] | truth).sum()
            self.assertGreater(overlap, 0.8, f"frame {i}")

        # A lone exclude dot on a hand-free spot must keep the rest of the subject.
        ys, xs = np.nonzero(masks[10])
        dot = {"points": [[float(xs.max() + 40), float(ys.mean()), 0]], "box": None}
        fixed = self.finish(self.api("POST", f"/tracks/{track['id']}/fix", {"marks": {"15": dot}}))["result"]
        self.assertEqual([v["number"] for v in fixed["versions"]], [1, 2])
        self.assertIn("15", fixed["versions"][-1]["marks"])

        section = self.section(track=track["id"], size="1:1")
        self.finish(self.api("POST", "/exports", section))
        inner = self.section(track=track["id"], first=10, count=10, framing="full", id="s2", name="Inner")
        self.assertIn("640x360", self.finish(self.api("POST", "/exports", inner))["result"]["name"])
        longer = self.section(track=track["id"], first=0, count=30)
        self.assertIn("Track it again", self.refused(400, "POST", base + "/exports", longer))

        self.assertEqual(len(self.api("POST", f"/tracks/{track['id']}/undo")["versions"]), 1)
        self.assertIn("no fix", self.refused(400, "POST", f"{base}/tracks/{track['id']}/undo"))

        job = self.api("POST", "/tracks", request)
        self.assertTrue(self.call("GET", "/api/loaded"))
        for _ in range(100):  # until it holds the model
            if any(j["id"] == job["id"] and j["status"] == "running" for j in self.api("GET", "/jobs")):
                break
            time.sleep(0.05)
        self.assertIn("in use", self.refused(409, "POST", "/api/unload"))
        self.raw("POST", f"/api/jobs/{job['id']}/cancel").close()
        self.finish(job, expect="cancelled")

        self.raw("POST", "/api/unload").close()
        self.assertFalse(self.call("GET", "/api/loaded"))
        fast = self.finish(self.api("POST", "/tracks", {**request, "count": 6, "model": "tiny_fast"}))
        self.assertEqual((fast["result"]["frames"], fast["result"]["model"]), (6, "tiny_fast"))


class IdleTests(unittest.TestCase):
    def test_unloads_when_idle_but_not_while_in_use(self):
        worker = Worker()
        self.addCleanup(worker.stop)

        def use():
            with self.assertRaisesRegex(EngineError, "Unknown model"):
                worker.call("track", {"model": "none"})

        with worker.lock:
            use()
            worker.unload_when_idle(0.01)
            time.sleep(1.5)
            self.assertTrue(worker.running)
        time.sleep(1.5)
        self.assertFalse(worker.running)
        with worker.lock:
            use()
        self.assertTrue(worker.running)


if __name__ == "__main__":
    unittest.main()
