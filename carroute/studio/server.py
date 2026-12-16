"""Loopback-only platform for DR data, training, models and simulation."""
from io import StringIO
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from carroute.data.drives import load_drives, read_jsonl
from carroute.deploy import available
from carroute.deploy.contract import ARCH as STEERING_ARCH
from carroute.eval.recorded import predict_drive
from carroute.eval.acceptance import export_report
from carroute.model.registry import DEFAULT_MODEL, MODELS
from carroute.scenarios.registry import SCENARIOS
from carroute.studio.contracts import (Edit, Experiment, Generate, Recipe, ReleasePlan, Replay, Selection,
                                       TestPlan, Trial, describe_contracts, SizeRequest)
from carroute.feasibility import SearchQueue
from carroute.train.algorithms import Pipeline, PIPELINES
from carroute.studio.library import read
from carroute.studio.profiles import Profile, Profiles, check_expert
from carroute.studio.workflow import Workflow, open_report

DIST = Path(__file__).resolve().parents[2] / "studio/dist"
MAX_UPLOAD = 64 * 1024 * 1024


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

    registry = Profiles(config, drives, root, epochs, reports, carla_port)
    app.state.workflow = registry.resolve(None)

    def selected(request: Request):
        return registry.resolve(request.headers.get("X-CarRoute-Profile"))

    @app.get("/api/contracts")
    def contracts():
        return describe_contracts()

    @app.get("/api/models/{model}/{file}")
    def fitting(model: str, file: str, request: Request, profile: str | None = None):
        # 浏览器直接加载图片或下载文件时无法附加工作区请求头。
        flow = registry.resolve(profile or request.headers.get("X-CarRoute-Profile"))
        # 只开放当前方案已登记模型的汇总图表，禁止任意文件路径。
        if model not in flow.weights or model == "baseline" or file not in ("fit.svg", "history.csv"):
            raise HTTPException(404)
        path = flow.weights[model].parent / file
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/svg+xml" if file == "fit.svg" else "text/csv")

    @app.post("/api/models/{model}/export/{kind}")
    def export_model(model: str, kind: str, flow: Workflow = Depends(selected)):
        from carroute.deploy.export import package
        if kind not in ("zip", "onnx"):
            raise HTTPException(404)
        # Serialize model initialization with Studio training. Never accept a
        # client-provided filesystem path and never include drive library files.
        with registry.lock, flow.lock:
            if model not in flow.models:
                raise HTTPException(404, "当前方案找不到模型")
            record = flow.models[model]
            if record["architecture"] != STEERING_ARCH:
                raise ValueError("需要直接转向模型，轨迹或 PPO 不能直接输出四轮请求角")
            if any(x.job["status"] == "running" for x in registry.opened.values()):
                raise HTTPException(409, "请等待当前任务完成")
            try:
                data = package(flow.weights[model], cfg=flow.cfg, expected_sha=record["sha256"],
                               only_model=kind=="onnx")
            except (ImportError, OSError) as exc:
                raise ValueError("请检查权重、SDK 源文件和 requirements-deploy.txt 依赖") from exc
        filename = f"steering-{record['sha256'][:12]}.{kind}"
        return Response(data, media_type="application/zip" if kind=="zip" else "application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/api/corrections/{model}")
    def corrections(model: str, flow: Workflow = Depends(selected)):
        if model not in flow.weights or model=="baseline":
            raise HTTPException(404)
        path=flow.weights[model].parent/"corrections.json"
        if not path.is_file():
            raise HTTPException(404)
        return read(path)

    @app.post("/api/profiles")
    def save_profile(item: Profile):
        return registry.save(item)

    @app.post("/api/profiles/preview")
    def preview(item: Profile):
        return check_expert(item.build(registry.base))

    searches = SearchQueue()

    @app.post("/api/sizes")
    def sizes(item: SizeRequest):
        return searches.start(item.profile.build(registry.base), item.model_dump(exclude={"profile"}))

    @app.get("/api/sizes/{key}")
    def size_result(key: str):
        return searches.get(key)

    @app.post("/api/sizes/{key}/cancel")
    def cancel_size(key: str):
        return searches.get(key, cancel=True)

    @app.post("/api/recipes/prepare")
    def prepare(item: Recipe):
        profile = registry.save(item.profile, reuse=True)
        return dict(**profile, trial=item.trial.model_dump())

    @app.get("/api/state")
    def state(flow: Workflow = Depends(selected)):
        lib = flow.library
        profiles = registry.listings()
        with flow.lock:
            info = {k: dict(name=v["name"], created=v["created"]) for k, v in lib.info.items()}
            return dict(fingerprint=lib.digest, drives=lib.listings()+list(flow.playback.values()),
                        versions=lib.versions.copy(), versionInfo=info, job=flow.job,
                        jobs=list(flow.history.values()), models=list(flow.models.values()),
                        reports=list(flow.reports.values()), preferred=flow.preferred,
                        releasePlan=flow.release_plan or ReleasePlan().model_dump(),
                        deployment=dict(architecture=STEERING_ARCH, available=available()),
                        pipelines=PIPELINES,workspace=str(lib.root), allowReal=lib.allow_real, carlaPort=flow.port, epochs=epochs,
                        vehicle=flow.cfg["vehicle"], scenario=flow.cfg["scenario"],
                        architectures={k: m.title for k, m in MODELS.items()}, defaultArchitecture=DEFAULT_MODEL,
                        scenarioTypes={k: sc.title for k, sc in SCENARIOS.items()},
                        profile=flow.profile_id, profiles=profiles)

    @app.get("/api/drive")
    def one(key: str, flow: Workflow = Depends(selected)):
        lib = flow.library
        if key in flow.playback:
            return flow.episode(key)
        if key not in lib.drives:
            raise HTTPException(404)
        return {"frames": lib.drives[key]}

    @app.post("/api/library/generate")
    def generate(item: Generate, flow: Workflow = Depends(selected)):
        lib = flow.library
        rows = generate_examples(flow.cfg, item.count, item.first)
        with flow.lock:
            return lib.add(rows, "仿真生成")

    @app.post("/api/library/edit")
    def edit(item: Edit, flow: Workflow = Depends(selected)):
        lib = flow.library
        with flow.lock:
            lib.edit(item.keys, item.model_dump(exclude={"keys"}, exclude_none=True))
            return {"updated": len(item.keys)}

    def import_batch(flow, payload):
        lib = flow.library
        try:
            rows = read_jsonl(StringIO(payload.decode("utf-8-sig")))
        except UnicodeError as exc:
            raise ValueError("请选择 UTF-8 编码的 JSONL") from exc
        with flow.lock:
            return lib.add(rows, "本机导入")

    @app.post("/api/library/import")
    async def upload(request: Request, flow: Workflow = Depends(selected)):
        lib = flow.library
        if not lib.allow_real:
            raise HTTPException(403, "请先用 --out 指定仓库外受控目录")
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload)+len(chunk) > MAX_UPLOAD:
                raise HTTPException(413, "单批最多 64 MiB，请按完整行程拆分")
            payload.extend(chunk)
        return await run_in_threadpool(import_batch, flow, payload)

    @app.post("/api/library/rebuild")
    def rebuild(item: Replay, flow: Workflow = Depends(selected)):
        with flow.lock:
            return flow.regenerate(item.key)

    @app.post("/api/sets")
    def save(item: Selection, flow: Workflow = Depends(selected)):
        lib = flow.library
        with flow.lock:
            return lib.save(item.model_dump(exclude={"name"}), item.name)

    @app.post("/api/predict/{model}")
    def predict(model: str, item: Replay, flow: Workflow = Depends(selected)):
        lib = flow.library
        with registry.lock, flow.lock:
            if any(x.job["status"] == "running" for x in registry.opened.values()):
                raise ValueError("请等待当前任务完成")
            if item.key not in lib.drives or model not in flow.models:
                raise ValueError("请选择模型及未参与闭环回放的原始行程")
            if flow.models[model]["architecture"] not in MODELS:
                raise ValueError("仅轨迹模型支持后轴位置对比。请使用闭环回放查看轮角和策略。")
            weights = flow.weights[model]
            if flow.checksum(weights) != flow.models[model]["sha256"]:
                raise ValueError("权重校验失败")
            return predict_drive(flow.cfg, weights, lib.drives[item.key])

    def generate_examples(cfg, count, first):
        try:
            return load_drives(cfg, [], count, first)
        except ValueError as exc:
            raise ValueError(f"专家示范未通过，整批未写入。请检查转角、速度和走廊尺寸。{exc}") from exc

    @app.post("/api/trial")
    def trial(item: Trial, flow: Workflow = Depends(selected)):
        if item.pipeline:
            Pipeline.model_validate(item.pipeline).preflight(flow.cfg,item.settings.model_dump(),None,
                [f"sim/{i}" for i in range(item.first,item.first+item.count)],item.test.model_dump())
        if item.test.mode == "carla" and not flow.port:
            raise ValueError("未启用本机 CARLA 端口")
        if max(item.first, item.test.seed) < min(item.first+item.count, item.test.seed+item.test.pairs):
            raise ValueError("评估种子与示范编号重叠")
        if flow.job["status"] == "running":
            raise ValueError("请等待当前训练结束")
        rows = generate_examples(flow.cfg, item.count, item.first)
        lib = flow.library
        keys = list(rows)
        cut = min(len(keys)-2, int(.8*len(keys)))
        end = len(keys) - (max(1, len(keys)//10) if item.three_way else 0)
        with registry.lock, flow.lock:
            if any(x.job["status"] == "running" for x in registry.opened.values()):
                raise ValueError("已有任务运行中")
            for k in keys:
                if k in lib.drives and (lib.drives[k] != rows[k] or lib.meta.get(lib.hashes[k], {}).get("archived")):
                    raise ValueError("试跑编号已占用或已归档，请使用其他起始编号")
            missing = {k: rows[k] for k in keys if k not in lib.drives}
            if missing:
                lib.add(missing, "快速试跑")
            version = lib.save(dict(fingerprint=lib.digest, train=keys[:cut], validation=keys[cut:end],
                                    holdout=keys[end:]),
                               f"试跑 {keys[0]} – {keys[-1]}")
            return registry.start(flow, version=version["id"], trial=item.model_dump(exclude={"pipeline"} if not item.pipeline else set()),
                                  **item.model_dump(exclude={"first", "count", "three_way"}))

    @app.post("/api/train/{version}")
    def train(version: str, item: Experiment = Experiment(), flow: Workflow = Depends(selected)):
        return registry.start(flow, version=version, **item.model_dump())

    @app.post("/api/evaluate/{model}")
    def test(model: str, plan: TestPlan, flow: Workflow = Depends(selected)):
        return registry.start(flow, model=model, test=plan.model_dump())

    @app.post("/api/release-plan")
    def save_plan(plan: ReleasePlan, flow: Workflow = Depends(selected)):
        return flow.set_plan(plan.model_dump())

    @app.post("/api/release/{model}")
    def release(model: str, plan: ReleasePlan, flow: Workflow = Depends(selected)):
        return registry.start(flow, model=model, test=plan.model_dump(), formal=True)

    @app.get("/api/reports/{key}/{file}")
    def download(key: str, file: str, request: Request, profile: str | None = None):
        flow = registry.resolve(profile or request.headers.get("X-CarRoute-Profile"))
        if key not in flow.paths or file not in ("summary.json", "cases.csv"):
            raise HTTPException(404)
        content = export_report(open_report(flow.paths[key]), file)
        headers = {"Content-Disposition": f'attachment; filename="{key}-{file}"'}
        if file == "cases.csv":
            return Response(content, media_type="text/csv", headers=headers)
        return JSONResponse(content, headers=headers)

    @app.post("/api/prefer/{model}")
    def prefer(model: str, flow: Workflow = Depends(selected)):
        with flow.lock:
            flow.pin(model)
            return {"preferred": model}

    @app.post("/api/stop/{run}")
    def stop(run: str, flow: Workflow = Depends(selected)):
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
