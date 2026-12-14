"""Local-only DR drive selection and training."""
import json
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from carroute.data.drives import fingerprint, split_rows, train_selected
from carroute.data.trajectory import TrajectorySpec, examples

DIST = Path(__file__).resolve().parents[2] / "studio/dist"


class Selection(BaseModel):
    fingerprint: str
    train: list[str]
    validation: list[str]


def create_app(config, drives, root, epochs, reports=()):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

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

    digest = fingerprint(drives)
    sets = root / digest[:16] / "sets"
    sets.mkdir(parents=True, exist_ok=True)
    summaries = []
    playback = {}
    for key, frames in drives.items():
        count = sum(1 for _ in examples(frames, config["sensor"], TrajectorySpec()))
        summaries.append(dict(key=key, frames=len(frames), windows=count, source=key.split("/")[0]))
    for idx, report in enumerate(reports):
        data = json.loads(report.read_text(encoding="utf8"))
        for i, ep in enumerate(data["episodes"]):
            key = f"eval/{idx+1}/{i+1}"
            playback[key] = dict(ep, vehicle=data["vehicle"], radius=data["scenario"]["cone_radius"],
                                 start=data.get("start"), site=data.get("site"))
            summaries.append(dict(key=key, frames=len(ep["frames"]), windows=0, source="eval",
                                  reason=ep["reason"]))
    usable = {r["key"] for r in summaries if r["windows"]}
    job = dict(status="idle", epochs=epochs)
    lock = Lock()

    def versions():
        return {p.stem: json.loads(p.read_text(encoding="utf8")) for p in sorted(sets.glob("*.json"))}

    @app.get("/api/state")
    def state():
        return dict(fingerprint=digest, drives=summaries, versions=versions(), job=job.copy())

    @app.get("/api/drive")
    def one(key: str):
        if key in playback:
            return playback[key]
        if key not in drives:
            raise HTTPException(404)
        return {"frames": drives[key]}

    @app.post("/api/sets")
    def save(item: Selection):
        if item.fingerprint != digest or not set(item.train+item.validation) <= usable:
            raise ValueError("数据已变更或行程没有有效窗口")
        split_rows(drives, item.train, item.validation)
        version = uuid4().hex[:12]
        (sets / (version+".json")).write_text(item.model_dump_json(), encoding="utf8")
        return {"id": version}

    def work(manifest, folder):
        def progress(epoch, loss):
            job.update(epoch=epoch, loss=loss)
        try:
            metrics = train_selected(config, drives, manifest, folder, epochs, progress)
            job.update(status="done", metrics=metrics)
        except Exception:
            job.update(status="failed")

    @app.post("/api/train/{version}")
    def train(version: str):
        with lock:
            records = versions()
            if version not in records:
                raise HTTPException(404)
            if job["status"] == "running":
                raise HTTPException(409)
            folder = sets.parent / "runs" / uuid4().hex[:12]
            job.clear()
            job.update(status="running", epoch=0, epochs=epochs, run=folder.name, version=version)
            Thread(target=work, args=(records[version], folder)).start()
            return job.copy()

    app.mount("/", StaticFiles(directory=DIST, html=True), name="studio")
    return app


def serve(config, drives, root, epochs, port, reports=()):
    uvicorn.run(create_app(config, drives, root, epochs, reports), host="127.0.0.1", port=port,
                access_log=False)
