"""Serve the frontend and delegate inference to the unchanged Part D app."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.api.demo_v1 import app as backend

FRONT = Path(__file__).resolve().parents[2] / "frontend"


@asynccontextmanager
async def lifespan(app):
    # A mounted app does not automatically receive startup events.
    async with backend.router.lifespan_context(backend):
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


def asset(path):
    return FileResponse(FRONT / path, headers={"Cache-Control": "no-store"})


@app.get("/")
def home():
    return asset("index.html")


@app.get("/style.css")
def styles():
    return asset("css/style.css")


@app.get("/app.js")
def javascript():
    return asset("js/app.js")


app.mount("/fonts", StaticFiles(directory=FRONT / "fonts"), name="fonts")
app.mount("/", backend)
