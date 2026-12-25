"""Local recognition engine. Only the course encoder computes embeddings."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch
from PIL import Image

from src.models.embedding import load_encoder

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "outputs/checkpoints/part_b/best.pt"
SETTINGS = ROOT / "configs/gallery_v1_centroid3.json"
STORE = Path.home() / ".local/share/lfw-course-v1/gallery.json"


def load_settings():
    for path in (SETTINGS, WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See PART_D.md for setup.")
    spec = json.loads(SETTINGS.read_text())
    if (
        spec["method"] != "centroid3"
        or spec["metric"] != "euclidean"
        or spec["epoch"] != 13
        or spec["dimension"] != 128
        or spec["enrollment_photos"] != 3
        or not spec["normalized"]
        or spec["decision"] != "accept if distance < cutoff_exclusive"
        or spec["checkpoint_sha256"] != hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    ):
        raise ValueError("Calibration and checkpoint mismatch")
    cuts = {int(k): float(v["cutoff_exclusive"]) for k, v in spec["cutoffs"].items()}
    if set(cuts) != set(range(1, 11)) or not all(0 < x < 2 for x in cuts.values()):
        raise ValueError("Invalid gallery cutoffs")
    return spec, cuts


def centroid(photos):
    a = np.asarray(photos, dtype=np.float32)
    if a.shape != (3, 128) or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4):
        raise ValueError("Expected three unit embeddings")
    mean = a.mean(0)
    norm = np.linalg.norm(mean)
    if norm < 1e-6:
        raise ValueError("Inconsistent enrolment")
    return mean / norm


def match(z, gallery, cuts):
    if not gallery:
        return "Unknown", None
    names = list(gallery)
    distances = np.linalg.norm(np.stack(list(gallery.values())) - z, axis=1)
    slot = int(distances.argmin())
    d = float(distances[slot])
    return (names[slot] if d < cuts[len(names)] else "Unknown"), d


class Engine:
    def __init__(self, store=STORE):
        self.spec, self.cuts = load_settings()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, meta = load_encoder(WEIGHTS, self.device)
        if (
            meta["epoch"] != 13
            or meta["manifest_sha256"] != self.spec["manifest_sha256"]
            or meta["dim"] != 128
            or not meta["normalized"]
            or meta["metric"] != "euclidean"
            or meta["preprocessing"]
            != {
                "rgb": True,
                "side": 112,
                "resize": "PIL bilinear",
                "scale": "float / 255",
                "internal": "2*x-1",
                "layout": "CHW",
            }
        ):
            raise ValueError("Wrong encoder or split")
        if not hasattr(cv2, "CascadeClassifier") or not hasattr(
            cv2.data, "haarcascades"
        ):
            raise RuntimeError(
                "OpenCV Haar detector required. Install one OpenCV 4.x wheel as in PART_D.md."
            )
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.detector.empty():
            raise RuntimeError("OpenCV frontal face detector unavailable")
        self.lock = RLock()
        self.store = store
        self.gallery = {}
        self.version = 0
        if store.exists():
            data = json.loads(store.read_text())
            if (
                data.get("method", "centroid3") != "centroid3"
                or data["model"] != self.spec["checkpoint_sha256"]
                or len(data["vectors"]) > 10
            ):
                raise ValueError("Incompatible local gallery")
            for name, values in data["vectors"].items():
                v = np.array(values, dtype=np.float32)
                if v.shape != (128,) or not np.isclose(np.linalg.norm(v), 1, atol=1e-4):
                    raise ValueError("Corrupt gallery vector")
                self.gallery[name] = v

    def info(self):
        with self.lock:
            return {
                "names": list(self.gallery),
                "count": len(self.gallery),
                "cutoff_exclusive": self.cuts.get(len(self.gallery)),
                "version": self.version,
            }

    def _commit(self, new):
        data = {
            "method": "centroid3",
            "model": self.spec["checkpoint_sha256"],
            "vectors": {k: v.tolist() for k, v in new.items()},
        }
        self.store.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", dir=self.store.parent, delete=False
            ) as tmp:
                path = Path(tmp.name)
                json.dump(data, tmp, allow_nan=False)
            os.replace(tmp.name, self.store)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        self.gallery = new
        self.version += 1

    @torch.inference_mode()
    def faces(self, frame):
        # Return detected boxes in original pixel coordinates. Add surrounding context for LFW.
        h, w = frame.shape[:2]
        scale = min(1.0, 800 / max(h, w))
        small = (
            cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
            if scale < 1
            else frame
        )
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        boxes = self.detector.detectMultiScale(gray, 1.1, 5, minSize=(44, 44))
        if len(boxes) > 32:
            raise ValueError("Too many detections for this local demo")
        crops, result = [], []
        for box in boxes:
            x, y, bw, bh = [round(v / scale) for v in box]
            cx, cy = x + bw // 2, y + bh // 2
            r = round(0.82 * max(bw, bh))
            # Shift the square inside the image rather than stretching a clipped rectangle.
            side = min(2 * r, h, w)
            left = max(0, min(cx - side // 2, w - side))
            top = max(0, min(cy - side // 2, h - side))
            crop = frame[top : top + side, left : left + side]
            rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            rgb = rgb.resize((112, 112), Image.Resampling.BILINEAR)
            crops.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255)
            result.append([x, y, min(x + bw, w), min(y + bh, h)])
        if not crops:
            return []
        vectors = self.model(torch.stack(crops).to(self.device)).cpu().numpy()
        if vectors.shape != (len(result), 128) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Invalid model output")
        return list(zip(result, vectors))

    def enrol(self, name, frames):
        name = name.strip()
        if (
            not name
            or len(name) > 60
            or not name.isprintable()
            or name.casefold() == "unknown"
        ):
            raise ValueError("Use a valid name of 1 to 60 characters")
        if (
            len(frames) != 3
            or len({hashlib.sha256(f.tobytes()).digest() for f in frames}) != 3
        ):
            raise ValueError("Use three distinct photos")
        with self.lock:
            if name.casefold() in {n.casefold() for n in self.gallery}:
                raise ValueError("Name already enrolled")
            if len(self.gallery) >= 10:
                raise ValueError("Gallery limit is ten people")
            photos = []
            for k, frame in enumerate(frames, 1):
                faces = self.faces(frame)
                if len(faces) != 1:
                    raise ValueError(
                        f"Photo {k}: detected {len(faces)} faces, expected one"
                    )
                photos.append(faces[0][1])
            self._commit({**self.gallery, name: centroid(photos)})
            return self.info()

    def remove(self, name):
        with self.lock:
            if name not in self.gallery:
                raise ValueError("Name not found")
            self._commit({k: v for k, v in self.gallery.items() if k != name})
            return self.info()

    def recognize(self, frame):
        with self.lock:
            found = []
            for box, z in self.faces(frame):
                name, d = match(z, self.gallery, self.cuts)
                found.append({"box": box, "name": name, "distance": d})
            return {
                "faces": found,
                "cutoff_exclusive": self.cuts.get(len(self.gallery)),
                "gallery_version": self.version,
            }
