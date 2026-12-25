"""One local Uvicorn worker. Open /docs to exercise the HTTP routes."""

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.api.gallery_v1 import Engine
from src.api.stream_v1 import Stream

MB = 1024 * 1024


@asynccontextmanager
async def lifespan(api):
    api.state.engine = Engine()
    yield


app = FastAPI(lifespan=lifespan, title="LFW local demo")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def local(headers):
    origin = headers.get("origin")
    host = headers.get("host")
    return origin is None or origin in (f"http://{host}", f"https://{host}")


@app.middleware("http")
async def local_only(request, call_next):
    if not local(request.headers):
        return JSONResponse({"detail": "Local demo only"}, status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def bad_input(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


def decode(raw):
    if not raw or len(raw) > 10 * MB:
        raise ValueError("Expected an image of at most 10 MiB")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if (
                min(im.size) < 32
                or max(im.size) > 8192
                or im.width * im.height > 16000000
            ):
                raise ValueError("Unsupported image dimensions")
            return cv2.cvtColor(
                np.asarray(ImageOps.exif_transpose(im).convert("RGB")),
                cv2.COLOR_RGB2BGR,
            )
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as e:
        raise ValueError("Provide a valid JPEG or PNG") from e


@app.get("/", include_in_schema=False)
def console():
    return FileResponse(Path(__file__).with_name("check.html"))


@app.get("/health")
def health():
    engine = app.state.engine
    return {
        "ready": True,
        "device": engine.device,
        "epoch": 13,
        "method": "centroid3",
        "gallery_size": engine.info()["count"],
    }


@app.get("/gallery")
def gallery():
    return app.state.engine.info()


@app.post("/enrol")
def enrol(name: Annotated[str, Form()], photos: Annotated[list[UploadFile], File()]):
    if len(photos) != 3:
        raise ValueError("Select exactly three photos")
    return app.state.engine.enrol(
        name, [decode(p.file.read(10 * MB + 1)) for p in photos]
    )


@app.delete("/gallery")
def remove(name: str):
    return app.state.engine.remove(name)


@app.post("/recognize/image")
def image(file: Annotated[UploadFile, File()]):
    start = perf_counter()
    frame = decode(file.file.read(10 * MB + 1))
    result = app.state.engine.recognize(frame)
    return dict(
        result,
        width=frame.shape[1],
        height=frame.shape[0],
        latency_ms=round(1000 * (perf_counter() - start), 2),
    )


@app.post("/recognize/video")
def video(file: Annotated[UploadFile, File()], stride: int = Query(3, ge=2, le=4)):
    stream = Stream(app.state.engine, stride)
    results = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        size = 0
        with path.open("wb") as out:
            while chunk := file.file.read(MB):
                if size == 0 and chunk[4:8] != b"ftyp":
                    raise ValueError("Use a standard MP4 clip")
                size += len(chunk)
                if size > 100 * MB:
                    raise ValueError("Maximum clip size is 100 MiB")
                out.write(chunk)
        cap = cv2.VideoCapture(str(path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Cannot read MP4 frame rate")
            start = perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if (
                    len(results) >= 3600
                    or frame.shape[0] * frame.shape[1] > 3840 * 2160
                ):
                    raise ValueError("Maximum 3600 frames at up to 4K")
                item = stream.step(frame)
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                if (
                    not np.isfinite(stamp)
                    or stamp < 0
                    or (results and stamp <= results[-1]["time_ms"])
                ):
                    stamp = max(
                        len(results) * 1000 / fps,
                        results[-1]["time_ms"] + 1000 / fps if results else 0,
                    )
                results.append(dict(item, time_ms=stamp))
            elapsed = perf_counter() - start
        finally:
            cap.release()
    if not results:
        raise ValueError("No decodable frames")
    return {
        "source_fps": fps,
        "processing_fps": len(results) / max(elapsed, 1e-9),
        "stride": stride,
        "frames": results,
    }


@app.websocket("/ws/webcam")
async def webcam(ws: WebSocket, stride: int = 3):
    if not local(ws.headers) or stride not in (2, 3, 4):
        await ws.close(code=1008)
        return
    await ws.accept()
    stream = Stream(app.state.engine, stride)
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            raw = message.get("bytes")
            if raw is None:
                await ws.send_json({"detail": "Send a binary JPEG or PNG"})
                continue
            start = perf_counter()
            try:
                frame = await run_in_threadpool(decode, raw)
                result = await run_in_threadpool(stream.step, frame)
                result["latency_ms"] = round((perf_counter() - start) * 1000, 2)
                await ws.send_json(result)
            except ValueError as exc:
                await ws.send_json({"detail": str(exc)})
    except WebSocketDisconnect:
        return
