"""A new Stream per video or socket. Only Engine owns the shared model."""

from time import perf_counter

import cv2


def gray_view(frame):
    """Bound tracking cost even for a high-resolution video."""
    h, w = frame.shape[:2]
    if max(w, h) > 640:
        scale = 640 / max(w, h)
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def follow(before, now, faces, width, height):
    """Estimate translation of each inner face patch. Drop uncertain tracks."""
    h, w = now.shape
    sx, sy = w / width, h / height
    moved = []
    for item in faces:
        x1, y1, x2, y2 = item["box"]
        left, top = round(x1 * sx), round(y1 * sy)
        bw, bh = round((x2 - x1) * sx), round((y2 - y1) * sy)
        if min(bw, bh) < 10:
            continue
        # Use the inner 60% so that the background has less influence.
        x, y = left + bw // 5, top + bh // 5
        patch = before[y : top + bh - bh // 5, x : left + bw - bw // 5]
        if patch.size == 0 or patch.std() < 3:
            continue
        radius = max(5, round(0.30 * max(bw, bh)))
        a, b = max(0, x - radius), max(0, y - radius)
        area = now[b : y + patch.shape[0] + radius, a : x + patch.shape[1] + radius]
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < 0.60:
            continue
        dx, dy = round((a + u - x) / sx), round((b + v - y) / sy)
        box = [
            max(0, x1 + dx),
            max(0, y1 + dy),
            min(width, x2 + dx),
            min(height, y2 + dy),
        ]
        if box[2] > box[0] and box[3] > box[1]:
            moved.append(dict(item, box=box))
    return moved


class Stream:
    def __init__(self, engine, stride):
        if stride not in (2, 3, 4):
            raise ValueError("Use stride 2, 3 or 4")
        self.engine, self.stride = engine, stride
        self.index = 0
        self.prev = self.gray = self.shape = None

    def step(self, frame):
        start = perf_counter()
        h, w = frame.shape[:2]
        fresh = (
            self.prev is None
            or self.index % self.stride == 0
            or self.shape != (h, w)
            or self.prev["gallery_version"] != self.engine.version
        )
        if fresh:
            self.prev = self.engine.recognize(frame)
            self.shape = (h, w)
            self.source = self.index
            self.gray = gray_view(frame) if self.prev["faces"] else None
        elif self.prev["faces"]:
            current = gray_view(frame)
            boxes = follow(self.gray, current, self.prev["faces"], w, h)
            self.prev = dict(self.prev, faces=boxes)
            self.gray = current
        item = dict(
            self.prev,
            frame=self.index,
            width=w,
            height=h,
            inferred=fresh,
            source_frame=self.source,
            processing_ms=round((perf_counter() - start) * 1000, 3),
        )
        self.index += 1
        return item
