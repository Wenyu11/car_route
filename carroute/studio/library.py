"""Persistent local batches and immutable, CLI-compatible data splits."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from carroute.data.drives import fingerprint, split_rows
from carroute.data.trajectory import TrajectorySpec, examples
from carroute.perception.cone_stream import cone_xy, dr_pose

REPO = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def identifier():
    return uuid4().hex[:12]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def describe(cfg, key, rows):
    spec = TrajectorySpec()
    previous = None
    gaps = empty = 0
    for i, row in enumerate(rows, 1):
        stamp = row["ts_us"]
        if previous is not None:
            if stamp <= previous:
                raise ValueError(f"{key} 第 {i} 帧时间戳重复或逆序")
            gaps += int(stamp-previous > spec.max_gap_us)
        if row.get("pose_ts_us", stamp) != stamp:
            raise ValueError(f"{key} 第 {i} 帧位姿与感知时间戳不一致")
        previous = stamp
        try:
            dr_pose(row["rear_pose_dr"], heading_format=spec.heading_format)
            empty += int(not len(cone_xy(row["cones_dr"])))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{key} 第 {i} 帧位姿或锥桶坐标格式错误") from exc
    count = sum(1 for _ in examples(rows, cfg["sensor"], spec))
    return dict(key=key, source=key.split("/")[0], frames=len(rows), windows=count,
                gaps=gaps, empty=empty, duration=(rows[-1]["ts_us"]-rows[0]["ts_us"])/1e6)


def layout_key(key):
    # A corrected replay and its original layout must stay on the same side of a split.
    return key.split("@")[0]


class Library:
    def __init__(self, cfg, drives, root):
        self.cfg = cfg
        self.root = root.resolve()
        self.allow_real = not self.root.is_relative_to(REPO)
        if not self.allow_real and any(k.startswith("real/") for k in drives):
            raise ValueError("请用 --out 指定仓库外的受控目录")
        profile = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
        self.path = self.root / "studio" / profile
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / "config.json").exists():
            write(self.path / "config.json", cfg)
        self.drives = dict(drives)
        self.origin = {}
        for path in sorted((self.path / "batches").glob("*.json")):
            batch = read(path)
            for key, rows in batch["drives"].items():
                if key.startswith("real/") and not self.allow_real:
                    raise ValueError("请将实车工作区移至仓库外的受控目录")
                if key in self.drives and self.drives[key] != rows:
                    raise ValueError(f"编号冲突 {key}，请选择不同工作目录")
                self.drives[key] = rows
                self.origin[key] = batch["origin"]
        self.summaries = {k: describe(cfg, k, v) for k, v in self.drives.items()}
        self.digest = fingerprint(self.drives)
        self.meta_file = self.path / "metadata.json"
        self.meta = read(self.meta_file) if self.meta_file.exists() else {}
        self.hashes = {k: fingerprint({k: v}) for k, v in self.drives.items()}
        self.versions = {}
        self.info = {}
        # Index sets from the original drive browser before the next append.
        for file in (self.root / self.digest[:16] / "sets").glob("*.json"):
            item = read(file)
            if item["fingerprint"] == self.digest:
                self.versions[file.stem] = item
                meta = dict(name=file.stem, created="", keys=list(self.drives),
                            digest=self.digest, members=self.hashes.copy())
                index = self.path / "versions" / file.name
                if not index.exists():
                    write(index, meta)
        for file in (self.path / "versions").glob("*.json"):
            meta = read(file)
            if all(self.hashes.get(k) == h for k, h in meta["members"].items()):
                self.info[file.stem] = meta
                self.versions[file.stem] = read(self.manifest(meta["digest"], file.stem))
        # 历史两组清单只在读取时补空测试集，不改动原始文件和指纹。
        for item in self.versions.values():
            item.setdefault("holdout", [])

    def manifest(self, digest, version):
        return self.root / digest[:16] / "sets" / (version+".json")

    def listings(self):
        return [dict(row, origin=self.origin.get(k, ""), **self.meta.get(self.hashes[k], {}))
                for k, row in self.summaries.items()]

    def add(self, drives, origin):
        if not drives:
            raise ValueError("没有可导入的行程")
        if set(drives) & self.drives.keys():
            raise ValueError("已有相同行程编号，请检查数据或更换生成起始编号")
        summaries = {k: describe(self.cfg, k, v) for k, v in drives.items()}
        digest = fingerprint({**self.drives, **drives})
        write(self.path / "batches" / (identifier()+".json"),
              dict(drives=drives, origin=origin, created=now()))
        self.hashes.update({k: fingerprint({k: v}) for k, v in drives.items()})
        self.drives.update(drives)
        self.summaries.update(summaries)
        self.origin.update(dict.fromkeys(drives, origin))
        self.digest = digest
        return dict(keys=list(drives))

    def edit(self, keys, fields):
        if not keys or not set(keys) <= self.drives.keys() or not fields:
            raise ValueError("请选择可管理的行程")
        updated = self.meta.copy()
        for key in keys:
            h = self.hashes[key]
            updated[h] = {**updated.get(h, {}), **fields}
        write(self.meta_file, updated)
        self.meta = updated

    def save(self, manifest, name):
        manifest = {"holdout": [], **manifest}
        train, valid = manifest["train"], manifest["validation"]
        if manifest["fingerprint"] != self.digest:
            raise ValueError("数据已变更，请刷新后再保存")
        holdout = manifest.get("holdout", [])
        split_rows(self.drives, train, valid, holdout)
        if any(not self.summaries[k]["windows"] or self.meta.get(self.hashes[k], {}).get("archived")
               for k in train+valid+holdout):
            raise ValueError("已归档或无有效窗口的行程不可加入新版本")
        version = identifier()
        meta = dict(name=name.strip() or version, created=now(), digest=self.digest,
                    members=self.hashes.copy(), keys=list(self.drives))
        write(self.manifest(self.digest, version), manifest)
        write(self.path / "versions" / (version+".json"), meta)
        self.versions[version] = manifest
        self.info[version] = meta
        return {"id": version}

    def snapshot(self, version):
        if version not in self.versions:
            raise ValueError("找不到数据集版本，请检查启动时的行程来源")
        return ({k: self.drives[k] for k in self.info[version]["keys"]}, self.versions[version])
