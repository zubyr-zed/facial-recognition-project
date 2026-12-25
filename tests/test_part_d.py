import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.api import demo_v1 as api
from src.api.gallery_v1 import Engine, centroid, load_settings, match


class GalleryChecks(unittest.TestCase):
    def setUp(self):
        self.z = np.eye(128, dtype=np.float32)[0]

    def test_calibration_file(self):
        _config, cuts = load_settings()
        expected = [
            0.866132,
            0.780461,
            0.725134,
            0.690918,
            0.675422,
            0.649971,
            0.641095,
            0.640318,
            0.613792,
            0.599321,
        ]
        np.testing.assert_allclose(
            [cuts[k] for k in range(1, 11)], expected, rtol=0, atol=0.00000051
        )

    def test_centroid(self):
        result = centroid(np.eye(128, dtype=np.float32)[:3])
        np.testing.assert_allclose(result[:3], np.full(3, 1 / np.sqrt(3)), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1, places=5)

    def test_empty(self):
        self.assertEqual(match(self.z, {}, {}), ("Unknown", None))

    def test_strict_boundary(self):
        self.assertEqual(match(-self.z, {"A": self.z}, {1: 2})[0], "Unknown")

    def test_size_and_nearest(self):
        self.assertEqual(
            match(self.z, {"A": -self.z, "B": self.z}, {2: 0.7}), ("B", 0.0)
        )

    def test_enrolment(self):
        with TemporaryDirectory() as d:
            engine = Engine.__new__(Engine)
            engine.store = Path(d) / "sample.json"
            engine.lock = RLock()
            engine.version = 0
            engine.gallery = {}
            engine.cuts = {1: 0.8}
            engine.spec = {"checkpoint_sha256": "mock"}
            engine.faces = Mock(return_value=[([0, 0, 1, 1], self.z)])
            pics = [np.full((8, 8, 3), i, np.uint8) for i in range(3)]
            with self.assertRaises(ValueError):
                engine.enrol("First", [pics[0]] * 3)
            self.assertEqual(engine.enrol("First", pics)["count"], 1)
            with self.assertRaises(ValueError):
                engine.enrol("first", pics)
            self.assertEqual(engine.remove("First")["count"], 0)

    def test_stride(self):
        e = Mock(version=0)
        e.recognize.return_value = {"faces": [], "gallery_version": 0}
        stream = api.Stream(e, 3)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(
            [stream.step(frame)["inferred"] for _ in range(5)],
            [True, False, False, True, False],
        )
        e.version = 1
        self.assertTrue(stream.step(frame)["inferred"])

    def test_api(self):
        buf = BytesIO()
        Image.new("RGB", (100, 100)).save(buf, "PNG")
        with patch.object(api, "Engine") as factory:
            e = factory.return_value
            e.version = 0
            e.device = "cpu"
            e.info.return_value = {"count": 0, "names": []}
            e.recognize.return_value = {
                "faces": [],
                "gallery_version": 0,
                "cutoff_exclusive": None,
            }
            with TestClient(api.app, base_url="http://127.0.0.1") as c:
                self.assertTrue(c.get("/health").json()["ready"])
                self.assertEqual(
                    c.post(
                        "/recognize/image", files={"file": ("x.jpg", b"bad")}
                    ).status_code,
                    400,
                )
                r = c.post(
                    "/recognize/image", files={"file": ("x.png", buf.getvalue())}
                )
                self.assertEqual(r.json()["faces"], [])
                self.assertEqual(
                    c.post(
                        "/recognize/video?stride=1", files={"file": ("x.mp4", b"bad")}
                    ).status_code,
                    422,
                )
                with c.websocket_connect("ws://127.0.0.1/ws/webcam?stride=2") as ws:
                    for flag in (True, False, True):
                        ws.send_bytes(buf.getvalue())
                        self.assertEqual(ws.receive_json()["inferred"], flag)
            factory.assert_called_once()


class MotionChecks(unittest.TestCase):
    def test_translation_and_loss(self):
        rng = np.random.default_rng(77)
        frame = rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)
        e = Mock(version=0)
        e.recognize.return_value = {
            "faces": [{"box": [40, 40, 100, 100], "name": "A", "distance": 0.32}],
            "gallery_version": 0,
        }
        stream = api.Stream(e, 4)
        a = stream.step(frame)
        b = stream.step(np.roll(frame, 6, axis=1))
        self.assertEqual(b["faces"][0]["box"], [46, 40, 106, 100])
        self.assertEqual(a["faces"][0]["box"], [40, 40, 100, 100])
        self.assertEqual(b["source_frame"], 0)
        self.assertEqual(stream.step(np.zeros_like(frame))["faces"], [])
        e.recognize.assert_called_once()

    def test_all_strides(self):
        for stride in (2, 3, 4):
            e = Mock(version=1)
            e.recognize.return_value = {"faces": [], "gallery_version": 1}
            stream = api.Stream(e, stride)
            frames = [stream.step(np.zeros((64, 64, 3), np.uint8)) for _ in range(9)]
            self.assertEqual(
                [r["frame"] for r in frames if r["inferred"]], list(range(0, 9, stride))
            )
            self.assertTrue(stream.step(np.zeros((96, 96, 3), np.uint8))["inferred"])
        with self.assertRaises(ValueError):
            api.Stream(e, 1)


class RealPipeline(unittest.TestCase):
    """Exercise the actual detector, checkpoint and routes without storing anyone's photos."""

    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "gallery.json"
        cls.e = Engine(cls.path)
        cls.frames = [
            np.random.default_rng(i).integers(0, 255, (128, 128, 3), np.uint8)
            for i in range(3)
        ]
        cls.images = [api.cv2.imencode(".png", im)[1].tobytes() for im in cls.frames]

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        for name in self.e.info()["names"]:
            self.e.remove(name)
        self.factory = patch.object(api, "Engine", return_value=self.e)
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.client = self.enterContext(
            TestClient(api.app, base_url="http://127.0.0.1")
        )

    def test_real_model(self):
        import torch

        self.assertFalse(self.e.model.training)
        self.assertFalse(self.e.detector.empty())
        with torch.inference_mode():
            z = self.e.model(torch.rand(2, 3, 112, 112, device=self.e.device))
        self.assertEqual(tuple(z.shape), (2, 128))
        self.assertTrue(
            torch.allclose(
                z.norm(dim=1), torch.ones(2, device=self.e.device), atol=1e-5
            )
        )

    def test_actual_detector_no_face(self):
        frame = np.zeros((128, 128, 3), np.uint8)
        self.assertEqual(self.e.recognize(frame)["faces"], [])
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").json()["epoch"], 13)

    def test_crop_enrol_restart_delete(self):
        fake = Mock()
        fake.detectMultiScale.return_value = [(12, 12, 90, 90)]
        with patch.object(self.e, "detector", fake):
            files = [("photos", ("a.png", raw)) for raw in self.images]
            r = self.client.post("/enrol", data={"name": "Demo"}, files=files)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(self.client.get("/gallery").json()["names"], ["Demo"])
            self.assertEqual(Engine(self.path).info()["names"], ["Demo"])
            result = self.client.post(
                "/recognize/image", files={"file": ("x.png", self.images[0])}
            ).json()
            self.assertEqual(result["faces"][0]["box"], [12, 12, 102, 102])
            self.assertIsNotNone(result["faces"][0]["distance"])
            self.assertEqual(
                self.client.delete("/gallery?name=Demo").json()["count"], 0
            )
            self.assertEqual(Engine(self.path).info()["count"], 0)

    def test_reject_bad_enrolments(self):
        for name in ("Unknown", "  ", "a" * 61):
            with self.assertRaises(ValueError):
                self.e.enrol(name, self.frames)
        with (
            patch.object(self.e, "faces", return_value=[None, None]),
            self.assertRaisesRegex(ValueError, "detected 2"),
        ):
            self.e.enrol("Test", self.frames)
        self.assertEqual(self.e.info()["count"], 0)

    def test_local_only(self):
        self.assertEqual(
            self.client.get(
                "/gallery", headers={"Origin": "https://other.example"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/health", headers={"host": "other.example"}).status_code,
            400,
        )

    def test_video(self):
        import cv2

        clip = Path(self.folder.name) / "test.mp4"
        writer = cv2.VideoWriter(
            str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (128, 128)
        )
        self.assertTrue(writer.isOpened(), "OpenCV requires MP4 support")
        for i in range(7):
            writer.write(np.full((128, 128, 3), i * 12, np.uint8))
        writer.release()
        result = self.client.post(
            "/recognize/video?stride=3", files={"file": ("demo.mp4", clip.read_bytes())}
        ).json()
        self.assertGreater(result["processing_fps"], 0)
        self.assertEqual(
            [f["source_frame"] for f in result["frames"]], [0, 0, 0, 3, 3, 3, 6]
        )
        self.assertAlmostEqual(result["frames"][-1]["time_ms"], 500, delta=1)
        self.assertEqual(
            self.client.post(
                "/recognize/video", files={"file": ("bad.mp4", b"bad")}
            ).status_code,
            400,
        )

    def test_socket_recovers(self):
        with self.client.websocket_connect("ws://127.0.0.1/ws/webcam?stride=4") as ws:
            ws.send_text("hi")
            self.assertIn("detail", ws.receive_json())
            ws.send_bytes(b"bad")
            self.assertIn("detail", ws.receive_json())
            for i in range(5):
                ws.send_bytes(self.images[0])
                self.assertEqual(ws.receive_json()["inferred"], i in (0, 4))

    def test_socket_rejects_stride(self):
        with (
            self.assertRaises(api.WebSocketDisconnect),
            self.client.websocket_connect("ws://127.0.0.1/ws/webcam?stride=5"),
        ):
            self.fail("Expected a policy close")

    def test_gallery_limit(self):
        z = np.eye(128, dtype=np.float32)[0]
        with patch.object(self.e, "faces", return_value=[([0, 0, 90, 90], z)]):
            for n in range(1, 11):
                result = self.e.enrol(str(n), self.frames)
                self.assertEqual(result["cutoff_exclusive"], self.e.cuts[n])
            with self.assertRaisesRegex(ValueError, "ten"):
                self.e.enrol("11", self.frames)
        self.assertEqual(self.e.info()["count"], 10)
