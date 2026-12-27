"""Integration checks with a temporary gallery and the frozen encoder."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api.gallery_v1 import Engine
from src.api.main import app


class Prototype(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        factory = patch(
            "src.api.demo_v1.Engine",
            side_effect=lambda: Engine(Path(folder.name) / "test.json"),
        )
        cls.factory = factory.start()
        cls.addClassCleanup(factory.stop)
        cls.client = cls.enterClassContext(TestClient(app, base_url="http://127.0.0.1"))
        cls.blank = cv2.imencode(".png", np.zeros((96, 96, 3), np.uint8))[1].tobytes()

    def test_page(self):
        for path, needle in (
            ("/", "<title>zed · Face recognition</title>"),
            ("/style.css", ".stage"),
            ("/app.js", "getUserMedia"),
        ):
            self.assertIn(needle, self.client.get(path).text)
        self.assertEqual(self.client.get("/src/api/gallery_v1.py").status_code, 404)

    def test_local_fonts(self):
        for name in ("Manrope_400Regular", "Manrope_700Bold", "DMMono_400Regular"):
            r = self.client.get(f"/fonts/{name}.ttf")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.content.startswith(bytes([0, 1, 0, 0])))

    def test_backend(self):
        for path in ("/health", "/gallery", "/docs", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get("/health").json()["epoch"], 13)
        self.factory.assert_called_once()

    def test_photo(self):
        r = self.client.post(
            "/recognize/image", files={"file": ("blank.png", self.blank)}
        )
        self.assertEqual(r.json()["faces"], [])
        self.assertEqual(
            self.client.post(
                "/recognize/image", files={"file": ("bad.jpg", b"x")}
            ).status_code,
            400,
        )

    def test_webcam(self):
        with self.client.websocket_connect("ws://127.0.0.1/ws/webcam?stride=2") as ws:
            for fresh in (True, False, True):
                ws.send_bytes(self.blank)
                self.assertEqual(ws.receive_json()["inferred"], fresh)

    def test_enrol_validation(self):
        r = self.client.post(
            "/enrol", data={"name": "Demo"}, files={"photos": ("a.png", self.blank)}
        )
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.get("/gallery").json()["count"], 0)
