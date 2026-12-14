"""Local model registry, one background worker and read-only simulation replays."""
import hashlib
from functools import lru_cache
from threading import Event, RLock, Thread

from carroute.data.drives import train_selected
from carroute.eval.report import evaluate
from carroute.scenarios.four_wheel import demonstration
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
        self.four = "steering" in self.cfg["vehicle"]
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
        self.pin_file = library.path / "preferred.json"
        self.preferred = read(self.pin_file) if self.pin_file.exists() else "baseline"
        base = REPO / "checkpoints" / ("four-wheel" if self.four else "dr")
        record = read(base / ("run.json" if self.four else "metrics.json"))
        self.register("baseline", "四轮转向基线" if self.four else "前轮转向基线",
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
            if "metrics" in job:
                path = self.model_path(job)
                if path.exists() and self.checksum(path) == job["sha256"]:
                    self.register(key, job["name"], path, job["metrics"], job["version"], job["created"])
            if job.get("report"):
                path = self.report_path(key)
                if path.exists():
                    self.add_report(key, path, job["name"], job["model"], job["created"])
            self.job = job

    @staticmethod
    def checksum(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def model_path(self, job):
        return self.library.root / job["digest"][:16] / "runs" / job["run"] / "trajectory.npz"

    def report_path(self, key):
        return self.library.path / "reports" / (key+".json")

    def register(self, key, name, path, metrics, version, created):
        self.weights[key] = path
        self.models[key] = dict(id=key, name=name, metrics=metrics, version=version,
                                created=created, sha256=self.checksum(path),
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
        can_rebuild = (self.four and data.get("motion") == "four_wheel_kinematic"
                       and data["vehicle"] == self.cfg["vehicle"] and data["scenario"] == self.cfg["scenario"])
        stats = {}
        for side in ("left", "right"):
            episodes = [e for e in eps if e["direction"] == side]
            stats[side] = [sum(e["reason"] == "success" for e in episodes), len(episodes)]
        self.paths[key] = path
        self.reports[key] = dict(id=key, name=name, model=model, created=created,
                                 town=(data.get("site") or {}).get("town"), seed=eps[0]["seed"],
                                 total=len(eps), passed=sum(e["reason"] == "success" for e in eps),
                                 min_gap=min(e["min_gap_m"] for e in eps), **stats)
        for index, ep in enumerate(eps):
            row = f"eval/{key}/{index+1}"
            self.playback[row] = dict(key=row, report=key, source="eval", windows=0,
                                      frames=len(ep["frames"]), reason=ep["reason"], direction=ep["direction"],
                                      seed=ep["seed"], gap=ep["min_gap_m"], rebuild=can_rebuild)

    def episode(self, key):
        record = self.playback[key]
        data = open_report(self.paths[record["report"]])
        return dict(data["episodes"][int(key.split("/")[-1])-1], vehicle=data["vehicle"],
                    radius=data["scenario"]["cone_radius"], start=data.get("start"), site=data.get("site"))

    def regenerate(self, key):
        record = self.playback.get(key)
        if not record or not record["rebuild"]:
            raise ValueError("只可重建当前四轮配置下的评估场景")
        seed, side = record["seed"], record["direction"]
        try:
            rows = list(demonstration(self.cfg, seed, replay_side=1 if side == "left" else -1))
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

    def start(self, *, version=None, model=None, name="", epochs=None, test=None):
        with self.lock:
            if self.job["status"] == "running":
                raise ValueError("已有任务运行中，请等待或停止当前任务")
            if test and test["mode"] == "carla" and not self.port:
                raise ValueError("启动工作台时需指定 --carla-port")
            key = identifier()
            self.stop.clear()
            snapshot = None
            if version:
                snapshot = self.library.snapshot(version)
                model = key
                name = name.strip() or self.library.info[version]["name"] + " · " + key[:5]
                digest = snapshot[1]["fingerprint"]
                members = snapshot[1]["train"] + snapshot[1]["validation"]
            else:
                if model not in self.models or not test:
                    raise ValueError("请选择可用模型")
                name = name.strip() or self.models[model]["name"]
                digest = ""
                if model == "baseline":
                    members = [f"sim/{i}" for i in range(1000, 1060)]
                else:
                    selection = read(self.weights[model].parent / "run.json")["selection"]
                    members = selection["train"] + selection["validation"]
            if test:
                seen = {layout_key(k) for k in members}
                if any(f"sim/{i}" in seen for i in range(test["seed"], test["seed"]+test["pairs"])):
                    raise ValueError("评估种子与训练或验证场景重合，请更换起始种子")
            self.job = {}
            self.update(run=key, model=model, status="running", stage="train" if version else "evaluate",
                        created=now(), version=version, name=name, epoch=0, epochs=epochs or self.default_epochs,
                        digest=digest, losses=[], test=test, completed=0, passed=0)
            Thread(target=self.work, args=(snapshot,), name="studio-worker").start()
            return self.job.copy()

    def work(self, snapshot):
        def epoch_end(number, loss):
            self.update(epoch=number, losses=self.job["losses"] + [loss], loss=loss)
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
                metrics = train_selected(self.cfg, *snapshot, weights.parent, job["epochs"], epoch_end)
                with self.lock:
                    self.register(key, job["name"], weights, metrics, job["version"], job["created"])
                    self.update(metrics=metrics, sha256=self.models[key]["sha256"])
            test = job["test"]
            if test:
                self.check_stop()
                self.update(stage="evaluate")
                weights = self.weights[job["model"]]
                if self.checksum(weights) != self.models[job["model"]]["sha256"]:
                    raise ValueError("模型文件校验失败")
                report = evaluate(self.cfg, weights, test["seed"], test["pairs"],
                                  "center" if self.four else "align",
                                  host="127.0.0.1" if test["mode"] == "carla" else None,
                                  port=self.port, on_episode=result)
                path = self.report_path(key)
                write(path, report)
                with self.lock:
                    self.add_report(key, path, job["name"], job["model"], job["created"])
                    self.update(report=key)
            self.update(status="done", finished=now())
        except Cancelled:
            self.update(status="cancelled", finished=now())
        except Exception as exc:
            hint = "请检查数据集及输出目录" if self.job["stage"] == "train" else "请检查模型和场景配置"
            if self.job["stage"] == "evaluate" and self.job["test"]["mode"] == "carla":
                hint = "请检查本地 CARLA 0.9.16 实例、异步模式和场地占用"
            self.update(status="failed", error=f"{type(exc).__name__} · {hint}", finished=now())
