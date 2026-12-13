"""DataStore：数据目录管理 + manifest 索引。

目录布局：
  data/raw/{training,dagger,real}/  <prefix>_<ts>_<hash>.npz
  data/processed/                  combined_train.npz
  data/manifest.json               索引（文件路径 + 样本数）
"""
import hashlib
import json
import os
import time

from carroute.data.dataset import TransitionDataset
from carroute.data.schema import SCHEMA_VERSION

SOURCES = ("training", "dagger", "real")


class DataStore:
    def __init__(self, root="data"):
        self.root = root
        for s in SOURCES:
            os.makedirs(os.path.join(root, "raw", s), exist_ok=True)
        os.makedirs(os.path.join(root, "processed"), exist_ok=True)

    def add(self, dataset, source, prefix="demos"):
        if source not in SOURCES:
            raise KeyError(f"未注册数据源 '{source}'，可用: {SOURCES}")
        ts = time.strftime("%Y%m%d_%H%M%S")
        digest = hashlib.sha1(dataset.arrays["action"].tobytes()).hexdigest()[:8]
        name = f"{prefix}_{ts}_{digest}.npz"
        path = os.path.join(self.root, "raw", source, name)
        dataset.meta.setdefault("source", source)
        dataset.save(path)
        self._write_manifest()
        return path

    def list_raw(self, source=None):
        base = (os.path.join(self.root, "raw", source) if source
                else os.path.join(self.root, "raw"))
        out = []
        for dirpath, _, files in os.walk(base):
            for f in sorted(files):
                if f.endswith(".npz"):
                    out.append(os.path.join(dirpath, f))
        return out

    def load_all(self, source=None):
        return [TransitionDataset.load(p) for p in self.list_raw(source)]

    def build_processed(self, name="combined_train.npz", source=None):
        dsets = self.load_all(source)
        if not dsets:
            return None
        merged = TransitionDataset.merge(dsets)
        out = os.path.join(self.root, "processed", name)
        merged.save(out)
        self._write_manifest()
        return out

    def _write_manifest(self):
        files = self.list_raw()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "files": files,
            "counts": {p: TransitionDataset.load(p).n for p in files},
        }
        with open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return manifest
