"""Local, versioned review decisions and isolated training jobs."""
import json
import multiprocessing
import traceback
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from carroute.data.square import FORMAT, fingerprint, generate, select
from carroute.studio.traces import demo_traces


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _worker(config, folder, manifest):
    from carroute.train.square import SquareTrainer

    def progress(phase, current=0, total=0):
        _write(folder / "progress.json", dict(phase=phase, current=current, total=total))

    try:
        SquareTrainer(config).train(folder, selection=manifest, report=progress)
        progress("done")
    except Exception:
        (folder / "error.log").write_text(traceback.format_exc(), encoding="utf8")
        progress("failed")
        raise


class Workspace:
    def __init__(self, config, root):
        self.config = config
        self.episodes = generate(config)
        self.rows = demo_traces(config, self.episodes)
        self.source = fingerprint(self.episodes)
        self.samples = {e.seed: len(e.x) for e in self.episodes}
        self.root = Path(root) / self.source[:16]
        self.sets = self.root / "sets"
        self.runs = self.root / "runs"
        for directory in (self.sets, self.runs):
            directory.mkdir(exist_ok=True, parents=True)
        self.labels_path = self.root / "labels.json"
        self.labels = _read(self.labels_path) if self.labels_path.exists() else {}
        self.lock = Lock()
        self.worker = None
        self.active = None

    def annotate(self, seed, mark, note):
        with self.lock:
            if seed not in self.samples or mark not in ("none", "keep", "review", "exclude"):
                raise ValueError("无效的示范或标记")
            labels = {**self.labels, str(seed): dict(mark=mark, note=note.strip())}
            _write(self.labels_path, labels)
            self.labels = labels
            return labels[str(seed)]

    def versions(self):
        return sorted((_read(p) for p in self.sets.glob("*.json")),
                      key=lambda m: m["created"], reverse=True)

    def save(self, name, seeds):
        with self.lock:
            if not name.strip() or len(seeds) != len(set(seeds)) or not seeds:
                raise ValueError("填写名称并勾选至少一条轨迹，编号不能重复")
            if not set(seeds).issubset(self.samples):
                raise ValueError("只能选择当前示范库中的轨迹")
            labels = {str(s): self.labels[str(s)] for s in seeds if str(s) in self.labels}
            if any(item["mark"] == "exclude" for item in labels.values()):
                raise ValueError("请移除已剔除的轨迹，或先更改标记")
            manifest = dict(format=FORMAT, source=self.source, id=uuid4().hex[:12],
                            name=name.strip(), created=_now(), seeds=sorted(seeds),
                            samples=sum(self.samples[s] for s in seeds), labels=labels)
            _write(self.sets / (manifest["id"] + ".json"), manifest)
            return manifest

    def start(self, version):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("已有训练正在进行")
            manifest = next((m for m in self.versions() if m["id"] == version), None)
            if manifest is None:
                raise ValueError("找不到该训练集版本")
            select(self.episodes, manifest)
            job = dict(id=uuid4().hex[:12], version=version, name=manifest["name"],
                       created=_now(), samples=manifest["samples"], count=len(manifest["seeds"]))
            folder = self.runs / job["id"]
            folder.mkdir()
            _write(folder / "job.json", job)
            _write(folder / "progress.json", dict(phase="preparing", current=0, total=0))
            self.worker = multiprocessing.get_context("spawn").Process(
                target=_worker, args=(self.config, folder, manifest), daemon=True)
            self.worker.start()
            self.active = job["id"]
            return job

    def jobs(self):
        with self.lock:
            jobs = []
            for path in self.runs.glob("*/job.json"):
                folder = path.parent
                job = {**_read(path), **_read(folder / "progress.json")}
                if job["phase"] == "done":
                    metrics = _read(folder / "training.json")
                    for key in ("bc_success", "ppo_success", "validation_n"):
                        job[key] = metrics[key]
                elif job["phase"] != "stopped" and (job["id"] != self.active or not self.worker.is_alive()):
                    job["phase"] = "failed"
                jobs.append(job)
            return sorted(jobs, key=lambda j: j["created"], reverse=True)

    def stop(self, job_id):
        with self.lock:
            if self.worker and self.active == job_id and self.worker.is_alive():
                self.worker.terminate()
                self.worker.join(timeout=5)
                folder = self.runs / job_id
                if _read(folder / "progress.json")["phase"] != "done":
                    _write(folder / "progress.json", dict(phase="stopped", current=0, total=0))
