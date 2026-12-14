"""Serve the local Vue build and a narrowly scoped API, never the project tree."""
import argparse
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

from carroute.common.config import load_config
from carroute.studio.traces import carla_traces, validation
from carroute.studio.workspace import Workspace

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "studio/dist"


class Annotation(BaseModel):
    source: str
    seed: StrictInt
    mark: Literal["keep", "review", "exclude", "none"]
    note: str = Field(max_length=240)


class Selection(BaseModel):
    source: str
    name: str = Field(max_length=64)
    seeds: list[StrictInt] = Field(max_length=10000)


def create_app(ws, reports=(), dist=DIST):
    @asynccontextmanager
    async def lifespan(app):
        yield
        ws.stop(ws.active)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    archives = {f"carla-{i}": carla_traces(ws.config, p) for i, p in enumerate(reports)}
    model_lock = Lock()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if ((origin and origin != f"http://{request.headers['host']}") or
                (request.method != "GET" and request.headers.get("x-carroute") != "studio")):
            return JSONResponse({"detail": "仅允许本机页面操作"}, 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, 400)

    @app.get("/api/state")
    def state():
        return dict(source=ws.source, labels=ws.labels, versions=ws.versions(),
                    reports={f"carla-{i}": p.name for i, p in enumerate(reports)},
                    folder=ws.root.as_posix(), jobs=ws.jobs(),
                    epochs=ws.config["square"]["epochs"], steps=ws.config["square"]["ppo_steps"])

    @lru_cache(maxsize=6)
    def validate(folder, stage):
        return validation(ws.config, folder / (stage + ".npz"))

    @app.get("/api/episodes/{source}")
    def episodes(source: str):
        if source == "demos":
            return ws.rows
        if source in archives:
            return archives[source]
        run, _, stage = source.partition("-")
        if stage not in ("bc", "ppo"):
            raise HTTPException(404)
        if run == "released":
            folder = ROOT / "checkpoints/square"
        elif any(job["id"] == run and job["phase"] == "done" for job in ws.jobs()):
            folder = ws.runs / run
        else:
            raise HTTPException(404)
        with model_lock:
            return validate(folder, stage)

    @app.post("/api/labels")
    def annotate(item: Annotation):
        if item.source != ws.source:
            raise ValueError("数据已更新，请刷新页面")
        return ws.annotate(item.seed, item.mark, item.note)

    @app.post("/api/sets")
    def save(item: Selection):
        if item.source != ws.source:
            raise ValueError("数据已更新，请刷新页面")
        return ws.save(item.name, item.seeds)

    @app.get("/api/jobs")
    def jobs():
        return ws.jobs()

    @app.post("/api/train/{version}")
    def train(version: str):
        return ws.start(version)

    @app.post("/api/stop/{job}")
    def stop(job: str):
        ws.stop(job)
        return ws.jobs()

    if dist is not None:
        app.mount("/", StaticFiles(directory=dist, html=True), name="studio")
    return app


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--config", default="configs/square.yaml")
    p.add_argument("--report", action="append", type=Path, default=[],
                   help="Explicit eval-square JSON with --traces (read only, repeatable)")
    args = p.parse_args(argv)
    if not (DIST / "index.html").is_file():
        p.error("Build the UI first: npm --prefix studio ci && npm --prefix studio run build")
    torch.set_num_threads(1)
    ws = Workspace(load_config(args.config), Path("artifacts/studio"))
    app = create_app(ws, args.report)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)
