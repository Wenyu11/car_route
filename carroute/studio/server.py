"""Loopback-only platform for DR data, training, models and simulation."""
from io import StringIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from carroute.data.drives import load_drives, read_jsonl
from carroute.eval.recorded import predict_drive
from carroute.studio.library import Library
from carroute.studio.workflow import Workflow

DIST = Path(__file__).resolve().parents[2] / "studio/dist"
MAX_UPLOAD = 64 * 1024 * 1024


class Selection(BaseModel):
    fingerprint: str
    train: list[str]
    validation: list[str]
    name: str = Field("", max_length=60)


class Edit(BaseModel):
    keys: list[str]
    note: str | None = Field(None, max_length=120)
    archived: bool | None = None


class Generate(BaseModel):
    first: int = Field(ge=0, le=1000000000)
    count: int = Field(ge=1, le=100)


class Replay(BaseModel):
    key: str


class TestPlan(BaseModel):
    mode: Literal["offline", "carla"]
    seed: int = Field(ge=0, le=1000000000)
    pairs: int = Field(ge=1, le=100)


class Experiment(BaseModel):
    name: str = Field("", max_length=60)
    epochs: int | None = Field(None, ge=1, le=200)
    test: TestPlan | None = None


def create_app(config, drives, root, epochs, reports=(), carla_port=None):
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

    lib = Library(config, drives, root)
    flow = Workflow(lib, epochs, reports, carla_port)
    app.state.workflow = flow

    @app.get("/api/state")
    def state():
        with flow.lock:
            info = {k: dict(name=v["name"], created=v["created"]) for k, v in lib.info.items()}
            return dict(fingerprint=lib.digest, drives=lib.listings()+list(flow.playback.values()),
                        versions=lib.versions.copy(), versionInfo=info, job=flow.job,
                        jobs=list(flow.history.values()), models=list(flow.models.values()),
                        reports=list(flow.reports.values()), preferred=flow.preferred,
                        workspace=str(lib.root), allowReal=lib.allow_real, carlaPort=flow.port, epochs=epochs,
                        vehicle=config["vehicle"], scenario=config["scenario"])

    @app.get("/api/drive")
    def one(key: str):
        if key in flow.playback:
            return flow.episode(key)
        if key not in lib.drives:
            raise HTTPException(404)
        return {"frames": lib.drives[key]}

    @app.post("/api/library/generate")
    def generate(item: Generate):
        rows = load_drives(config, [], item.count, item.first)
        with flow.lock:
            return lib.add(rows, "仿真生成")

    @app.post("/api/library/edit")
    def edit(item: Edit):
        with flow.lock:
            lib.edit(item.keys, item.model_dump(exclude={"keys"}, exclude_none=True))
            return {"updated": len(item.keys)}

    def import_batch(payload):
        try:
            rows = read_jsonl(StringIO(payload.decode("utf-8-sig")))
        except UnicodeError as exc:
            raise ValueError("请选择 UTF-8 编码的 JSONL") from exc
        with flow.lock:
            return lib.add(rows, "本机导入")

    @app.post("/api/library/import")
    async def upload(request: Request):
        if not lib.allow_real:
            raise HTTPException(403, "请先用 --out 指定仓库外受控目录")
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload)+len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "单批最多 64 MiB，请按完整行程拆分")
            payload.extend(chunk)
        return await run_in_threadpool(import_batch, payload)

    @app.post("/api/library/rebuild")
    def rebuild(item: Replay):
        with flow.lock:
            return flow.regenerate(item.key)

    @app.post("/api/sets")
    def save(item: Selection):
        with flow.lock:
            return lib.save(item.model_dump(exclude={"name"}), item.name)

    @app.post("/api/predict/{model}")
    def predict(model: str, item: Replay):
        with flow.lock:
            if flow.job["status"] == "running":
                raise ValueError("请等待当前任务完成")
            if item.key not in lib.drives or model not in flow.models:
                raise ValueError("请选择模型及未参与闭环回放的原始行程")
            weights = flow.weights[model]
            if flow.checksum(weights) != flow.models[model]["sha256"]:
                raise ValueError("权重校验失败")
            return predict_drive(config, weights, lib.drives[item.key])

    @app.post("/api/train/{version}")
    def train(version: str, item: Experiment = Experiment()):
        return flow.start(version=version, **item.model_dump())

    @app.post("/api/evaluate/{model}")
    def test(model: str, plan: TestPlan):
        return flow.start(model=model, test=plan.model_dump())

    @app.post("/api/prefer/{model}")
    def prefer(model: str):
        with flow.lock:
            flow.pin(model)
            return {"preferred": model}

    @app.post("/api/stop/{run}")
    def stop(run: str):
        with flow.lock:
            if flow.job.get("run") != run or flow.job["status"] != "running":
                raise ValueError("任务已结束")
            flow.stop.set()
            flow.update(stopping=True)
            return flow.job

    app.mount("/", StaticFiles(directory=DIST, html=True), name="studio")
    return app


def serve(config, drives, root, epochs, port, reports=(), carla_port=None):
    uvicorn.run(create_app(config, drives, root, epochs, reports, carla_port),
                host="127.0.0.1", port=port, access_log=False)
