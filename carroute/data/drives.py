"""One JSON object per frame. Local files are only read on explicit request."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from carroute.data.trajectory import TrajectorySpec
from carroute.scenarios.corner import synthetic
from carroute.model.registry import DEFAULT_MODEL
from carroute.scenarios.registry import expert_frames


def read_jsonl(lines):
    """Only retain the documented fields, even if a log has extra columns."""
    grouped = defaultdict(list)
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            row = {k: raw[k] for k in ("episode_id", "ts_us", "rear_pose_dr", "cones_dr")}
            if "pose_ts_us" in raw:
                row["pose_ts_us"] = raw["pose_ts_us"]
            if type(row["episode_id"]) is not int or type(row["ts_us"]) is not int:
                raise ValueError
            grouped[f'real/{row["episode_id"]}'].append(row)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"第 {number} 行不是有效的 DR 记录，请检查字段和整数时间戳") from exc
    return dict(grouped)


def load_drives(cfg, files, count, first=1000):
    drives = {}
    for i in range(first, first+count):
        rows = (expert_frames(cfg, i) if "steering" in cfg["vehicle"]
                else synthetic(cfg["scenario"], i))
        drives[f"sim/{i}"] = list(rows)
    for file in files:
        with Path(file).open(encoding="utf-8-sig") as src:
            grouped = read_jsonl(src)
        if grouped.keys() & drives.keys():
            raise ValueError("Duplicate real drive IDs across files")
        drives.update(grouped)
    return drives


def fingerprint(drives):
    digest = sha256()
    for key in sorted(drives):
        digest.update(json.dumps([key, drives[key]], sort_keys=True, allow_nan=False).encode())
    return digest.hexdigest()


def split_rows(drives, train, validation, holdout=()):
    keys = list(train) + list(validation) + list(holdout)
    if not train or not validation or len(keys) != len(set(keys)) or set(keys)-drives.keys():
        raise ValueError("Choose nonempty disjoint sets of known drives")
    # 左右镜像与补充示范共享同一布局，禁止跨组，即使行程编号后缀不同。
    groups = [{key.split("@")[0] for key in part} for part in (train, validation, holdout)]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("同一场景的原始行程与补充示范不能跨训练、验证和测试集")
    # Real and simulated IDs may coincide. Remap only after validating the split.
    ids = {key: i for i, key in enumerate(sorted(drives))}
    def rows(selection):
        for key in selection:
            for row in drives[key]:
                yield dict(row, episode_id=ids[key])
    return (rows(train), rows(validation), rows(holdout)) if holdout else (rows(train), rows(validation))


def train_selected(cfg, drives, manifest, folder, epochs, progress=None, *, settings=None,
                   initialize=None, parent=None, on_metrics=None):
    from carroute.train.figures import write_figures
    from carroute.train.trajectory import fit
    if manifest["fingerprint"] != fingerprint(drives):
        raise ValueError("Drive library changed, review selection again")
    parts = split_rows(drives, manifest["train"], manifest["validation"], manifest.get("holdout", []))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    training = dict(batch_size=32, seed=321, learning_rate=.001, optimizer_name="Adam",
                    objective="smooth_l1", architecture=DEFAULT_MODEL)
    training.update(settings or {})
    model, metrics = fit(*parts[:2], cfg["sensor"], TrajectorySpec(), epochs=epochs,
                         holdout_rows=parts[2] if len(parts) == 3 else None, on_metrics=on_metrics,
                         initialize=initialize, on_epoch=progress, **training)
    model.save(folder / "trajectory.npz")
    write_figures(folder, metrics, training)
    # 分组指纹只覆盖实际使用的行程。追加未选择的行程不会改变验证或测试集身份。
    split_hashes = {part: fingerprint({k: drives[k] for k in manifest[part]})
                    for part in ("train", "validation", "holdout") if manifest.get(part)}
    (folder / "run.json").write_text(json.dumps(dict(selection=manifest, epochs=epochs,
        split_hashes=split_hashes,
        training=training, parent=parent, vehicle=cfg["vehicle"], scenario=cfg["scenario"],
        metrics=metrics, sensor=cfg["sensor"]), indent=2), encoding="utf8")
    return metrics
