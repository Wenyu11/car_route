"""Local model registry, one background worker and read-only simulation replays."""
import hashlib
from functools import lru_cache
from threading import Event, RLock, Thread

from carroute.data.drives import train_selected
from carroute.eval.report import evaluate
from carroute.eval.acceptance import comparison_key, environments, release_verdict, summarize
from carroute.model.registry import DEFAULT_MODEL
from carroute.train.algorithms import Pipeline
from carroute.train.pipeline import run_pipeline
from carroute.scenarios.registry import expert_frames
from carroute.studio.library import REPO, identifier, now, read, write, layout_key


class Cancelled(Exception):
    pass


@lru_cache(maxsize=1)
def open_report(path):
    return read(path)


class Workflow:
    def __init__(self, library, epochs, reports, port):
        self.library = library
        self.cfg = library.cfg
        self.per_wheel = "steering" in self.cfg["vehicle"]
        self.four = self.per_wheel and not self.cfg["vehicle"].get("front_only")
        self.motion = "four_wheel_kinematic" if self.four else "front_only_kinematic"
        self.port = port
        self.lock = RLock()
        self.stop = Event()
        self.default_epochs = epochs
        self.job = dict(status="idle", epochs=epochs)
        self.history = {}
        self.models = {}
        self.weights = {}
        self.reports = {}
        self.playback = {}
        self.paths = {}
        self.jobs = library.path / "jobs"
        self.plan_file = library.path / "release-plan.json"
        self.release_plan = read(self.plan_file) if self.plan_file.exists() else None
        self.pin_file = library.path / "preferred.json"
        self.preferred = read(self.pin_file) if self.pin_file.exists() else "baseline"
        base = REPO / "checkpoints" / ("four-wheel" if self.four else "dr")
        record = read(base / ("run.json" if self.four else "metrics.json"))
        self.register("baseline", "四轮转向参考权重" if self.four else "前轮转向参考权重",
                      base / "trajectory.npz", record.get("metrics", record), "", "")
        for i, path in enumerate(reports, 1):
            self.add_report(str(i), path, "启动报告 " + str(i))
        for file in sorted(self.jobs.glob("*.json")):
            job = read(file)
            if job["status"] == "running":
                job.update(status="interrupted", error="服务已中断，请重新发起任务")
                write(file, job)
            self.history[job["run"]] = job
        for job in sorted(self.history.values(), key=lambda x: x["created"]):
            key = job["run"]
            for item in job.get("stages", []):
                stage_path = self.model_path(dict(job, run=item["id"]))
                if stage_path.exists() and self.checksum(stage_path) == item["sha256"]:
                    self.register(item["id"],item["name"],stage_path,read(stage_path.parent/"run.json")["metrics"],
                                  job["version"],job["created"])
            if "metrics" in job:
                path = self.model_path(job)
                if path.exists() and self.checksum(path) == job["sha256"]:
                    self.register(key, job["name"], path, job["metrics"], job["version"], job["created"])
            keys = job.get("reports") or ([job["report"]] if job.get("report") else [])
            for report_id in keys:
                path = self.report_path(report_id)
                if path.exists():
                    self.add_report(report_id, path, job["name"], job["model"], job["created"])
            if job.get("formal"):
                job["verdict"] = self.verdict(job) if job["status"] == "done" else "incomplete"
            self.job = job

    @staticmethod
    def checksum(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def model_path(self, job):
        return self.library.root / job["digest"][:16] / "runs" / job["run"] / "trajectory.npz"

    def report_path(self, key):
        return self.library.path / "reports" / (key+".json")

    def set_plan(self, plan):
        with self.lock:
            write(self.plan_file, plan)
            self.release_plan = plan.copy()
            return self.release_plan

    def verdict(self, job):
        # 在重启后也检查结果文件是否齐全，不能沿用已丢失报告的通过结论。
        results = {}
        for key in job.get("reports", []):
            item = self.reports.get(key)
            if (item and item["release"] == job["test"] and item["sha256"] == job["weight_sha256"]
                    and item["run"] == job["run"]):
                results[item["environment"]] = item["verdict"]
        return release_verdict(job["test"], results)

    def register(self, key, name, path, metrics, version, created):
        self.weights[key] = path
        record = read(path.parent / "run.json") if key != "baseline" else {}
        self.models[key] = dict(id=key, name=name, metrics=metrics, version=version,
                                created=created, sha256=self.checksum(path),
                                architecture=record.get("training", {}).get("architecture", DEFAULT_MODEL),
                                training=record.get("training"), parent=record.get("parent"),
                                algorithm=record.get("algorithm","bc"),detail=record.get("detail"),
                                pipeline=record.get("pipeline"),
                                split_hashes=record.get("split_hashes"),
                                epochs=record.get("epochs"),
                                location=str(path.relative_to(REPO if key == "baseline" else self.library.root)))

    def pin(self, key):
        if key not in self.models:
            raise ValueError("找不到模型")
        write(self.pin_file, key)
        self.preferred = key

    def add_report(self, key, path, name, model=None, created=""):
        data = open_report(path)
        eps = data["episodes"]
        if not eps:
            raise ValueError("报告没有可用的回放")
        if not model:
            model = next((k for k, m in self.models.items() if m["sha256"] == data.get("sha256")), None)
        can_rebuild = (self.per_wheel and data.get("motion") == self.motion
                       and data["vehicle"] == self.cfg["vehicle"] and data["scenario"] == self.cfg["scenario"])
        stats = summarize(data)
        self.paths[key] = path
        self.reports[key] = dict(id=key, name=name, model=model, created=created,
                                 town=(data.get("site") or {}).get("town"), seed=eps[0]["seed"],
                                 release=data.get("release"), run=data.get("run"), sha256=data.get("sha256"),
                                 comparison_key=comparison_key(data) if stats["complete_pairs"] else None,
                                 environment="carla" if data.get("site") else "offline", **stats)
        for index, ep in enumerate(eps):
            row = f"eval/{key}/{index+1}"
            self.playback[row] = dict(key=row, report=key, source="eval", windows=0,
                                      frames=len(ep["frames"]), reason=ep["reason"], direction=ep["direction"],
                                      seed=ep["seed"], gap=ep["min_gap_m"], rebuild=can_rebuild)

    def episode(self, key):
        record = self.playback[key]
        data = open_report(self.paths[record["report"]])
        payload = dict(data["episodes"][int(key.split("/")[-1])-1], vehicle=data["vehicle"],
                       radius=data["scenario"]["cone_radius"], start=data.get("start"), site=data.get("site"))
        # A separate nominal expert drive is for visual diagnosis only. It
        # cannot influence the evaluated policy, and it is not a DAgger label.
        if record["rebuild"] and data.get("architecture")=="steering_cnn_gru_v1":
            from carroute.train.steering import labelled
            try:
                rows,labels=labelled(self.cfg,f'sim/{payload["seed"]}@{payload["direction"]}')
                payload["reference"]=dict(poses=[r["rear_pose_dr"] for r in rows],
                                          target=[r["expert_target_deg"] for r in labels])
            except ValueError:
                payload["reference"]=None
        return payload

    def regenerate(self, key):
        record = self.playback.get(key)
        if not record or not record["rebuild"]:
            raise ValueError("只可重建当前车型及场景配置下的逐轮评估记录")
        seed, side = record["seed"], record["direction"]
        try:
            rows = expert_frames(self.cfg, seed, replay_side=1 if side == "left" else -1)
        except ValueError as exc:
            raise ValueError("专家轨迹也未通过，已阻止将失败轨迹加入训练库") from exc
        return self.library.add({f"sim/{seed}@{side}": rows}, f"补充示范 · {key}")

    def update(self, **fields):
        with self.lock:
            revised = {**self.job, **fields}
            key = revised["run"]
            write(self.jobs / (key+".json"), revised)
            self.history[key] = revised
            self.job = revised

    def check_stop(self):
        if self.stop.is_set():
            raise Cancelled

    def lineage(self, model):
        """Keep source data exclusions even through multiple rounds of fine-tuning."""
        if model == "baseline":
            return {split: [f"sim/{i}" for i in ids] for split, ids in
                    (("train", range(1000, 1048)), ("validation", range(1048, 1060)), ("holdout", ()))}
        record = read(self.weights[model].parent / "run.json")
        prior = (record.get("parent") or {}).get("lineage", {})
        return {k: sorted(set(record["selection"].get(k, [])) | set(prior.get(k, [])) |
                           ({f"sim/{s}" for s in record.get("extra_seeds",[])} if k=="train" else set()))
                for k in ("train", "validation", "holdout")}

    def start(self, *, version=None, model=None, name="", epochs=None, test=None,
              settings=None, initialize_from=None, trial=None, formal=False, pipeline=None):
        with self.lock:
            if self.job["status"] == "running":
                raise ValueError("已有任务运行中，请等待或停止当前任务")
            if test and "carla" in environments(test) and not self.port:
                raise ValueError("启动工作台时需指定 --carla-port")
            key = identifier()
            self.stop.clear()
            snapshot = None
            parent = None
            if version:
                snapshot = self.library.snapshot(version)
                model = key
                name = name.strip() or self.library.info[version]["name"] + " · " + key[:5]
                digest = snapshot[1]["fingerprint"]
                members = snapshot[1]["train"] + snapshot[1]["validation"] + snapshot[1].get("holdout", [])
                if initialize_from is not None:
                    if initialize_from not in self.models:
                        raise ValueError("当前方案找不到微调起点")
                    source = self.models[initialize_from]
                    if not pipeline and source["architecture"] != (settings or {}).get("architecture", DEFAULT_MODEL):
                        raise ValueError("微调时模型架构必须与初始权重一致")
                    if self.checksum(self.weights[initialize_from]) != source["sha256"]:
                        raise ValueError("初始权重校验失败")
                    lineage = self.lineage(initialize_from)
                    if set(map(layout_key, lineage["train"])) & set(map(layout_key, snapshot[1]["validation"])):
                        raise ValueError("验证行程已用于初始模型训练，请另选独立验证集")
                    # 测试布局在整条微调链中保持隔离。旧记录未保存 holdout 时按空集处理。
                    past_test = set(map(layout_key, lineage["holdout"]))
                    test_now = set(map(layout_key, snapshot[1].get("holdout", [])))
                    if (past_test.intersection(map(layout_key, snapshot[1]["train"] + snapshot[1]["validation"]))
                            or test_now.intersection(map(layout_key, lineage["train"] + lineage["validation"]))):
                        raise ValueError("测试集与父模型或当前模型的训练、验证场景重合")
                    members += lineage["train"] + lineage["validation"] + lineage["holdout"]
                    parent = dict(id=initialize_from, sha256=source["sha256"], lineage=lineage)
                if pipeline:
                    Pipeline.model_validate(pipeline).preflight(self.cfg,settings,source["architecture"] if parent else None,members,test)
            else:
                if model not in self.models or not test:
                    raise ValueError("请选择可用模型")
                name = name.strip() or self.models[model]["name"]
                digest = ""
                selection = self.lineage(model)
                members = selection["train"] + selection["validation"] + selection["holdout"]
            if test:
                seen = {layout_key(k) for k in members}
                if any(f"sim/{i}" in seen for i in range(test["seed"], test["seed"]+test["pairs"])):
                    raise ValueError("闭环种子与训练、验证或测试场景重合，请更换起始种子")
            self.job = {}
            if formal:
                self.set_plan(test)
            self.update(run=key, model=model, status="running", stage="train" if version else "evaluate",
                        created=now(), version=version, name=name, epoch=0, epochs=epochs or self.default_epochs,
                        digest=digest, losses=[], validation_losses=[], test=test, completed=0, passed=0,
                        formal=formal, reports=[], verdict="incomplete" if formal else None,
                        planned=2*test["pairs"]*len(environments(test)) if test else 0,
                        weight_sha256=self.models[model]["sha256"] if formal else None,
                        settings=settings, initialize_from=initialize_from, trial=trial,pipeline=pipeline, stages=[])
            Thread(target=self.work, args=(snapshot, parent), name="studio-worker").start()
            return self.job.copy()

    def work(self, snapshot, parent):
        def epoch_end(row):
            self.update(epoch=row["epoch"], losses=self.job["losses"] + [row["train_loss"]],
                        validation_losses=self.job["validation_losses"] + [row["validation_loss"]],
                        loss=row["train_loss"])
            self.check_stop()

        def result(ep):
            self.update(completed=self.job["completed"]+1,
                        passed=self.job["passed"]+int(ep["reason"] == "success"))
            self.check_stop()

        try:
            job = self.job
            key = job["run"]
            if snapshot:
                weights = self.model_path(job)
                initial = self.weights[parent["id"]] if parent else None
                if job.get("pipeline"):
                    def event(row=None, **changes):
                        if row is not None:
                            epoch_end(row)
                        self.update(**changes)

                    def publish(folder, record, last):
                        if last:
                            return
                        name = f'{job["name"]} · {record["algorithm"].upper()} {len(self.job["stages"])+1}'
                        with self.lock:
                            self.register(folder.name,name,folder/"trajectory.npz",record["metrics"],
                                          job["version"],job["created"])
                            item = dict(id=folder.name,name=name,sha256=record["sha256"])
                            self.update(stages=self.job["stages"]+[item])

                    metrics=run_pipeline(self.cfg,*snapshot,weights.parent,Pipeline.model_validate(job["pipeline"]),
                                         job["settings"],job["epochs"],source=initial,parent=parent,
                                         on_event=event,check=self.check_stop,publish=publish)
                else:
                    metrics = train_selected(self.cfg, *snapshot, weights.parent, job["epochs"], on_metrics=epoch_end,
                                             settings=job["settings"], parent=parent, initialize=initial)
                with self.lock:
                    self.register(key, job["name"], weights, metrics, job["version"], job["created"])
                    self.update(metrics=metrics, sha256=self.models[key]["sha256"])
            if job["test"]:
                self.evaluate_job(job, result)
            self.update(status="done", finished=now(),
                        verdict=self.verdict(self.job) if job["formal"] else None)
        except Cancelled:
            self.update(status="cancelled", finished=now())
        except Exception as exc:
            hint = "请检查数据集及输出目录" if self.job["stage"] == "train" else "请检查模型和场景配置"
            if self.job.get("active_mode") == "carla":
                hint = "请检查本地 CARLA 0.9.16 实例、异步模式和场地占用"
            if job.get("pipeline") and isinstance(exc,ValueError) and str(exc).startswith(("本轮","转向","当前行程","连续")):
                hint=str(exc)
            self.update(status="failed", error=f"{type(exc).__name__} · {hint}", finished=now())

    def evaluate_job(self, job, on_episode):
        """先持久化每个环境的独立报告。第二个环境失败时保留第一个环境的回放。"""
        test = job["test"]
        model = self.models[job["model"]]
        weights = self.weights[job["model"]]
        for mode in environments(test):
            self.check_stop()
            self.update(stage="evaluate", active_mode=mode)
            if self.checksum(weights) != model["sha256"]:
                raise ValueError("模型文件校验失败")
            report = evaluate(self.cfg, weights, test["seed"], test["pairs"],
                              "center" if self.per_wheel else "align",
                              host="127.0.0.1" if mode == "carla" else None,
                              port=self.port, on_episode=on_episode)
            if report["sha256"] != model["sha256"] or bool(report["site"]) != (mode == "carla"):
                raise ValueError("评估权重或环境不匹配")
            key = job["run"] + ("-" + mode if test["mode"] == "both" else "")
            report.update(run=job["run"], created=job["created"], release=test if job["formal"] else None,
                          dataset=dict(version=model["version"], split_hashes=model["split_hashes"]))
            report["statistics"] = summarize(report)
            path = self.report_path(key)
            write(path, report)
            with self.lock:
                self.add_report(key, path, job["name"], job["model"], job["created"])
                self.update(report=key, reports=self.job["reports"] + [key])
