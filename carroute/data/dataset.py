"""TransitionDataset：统一加载 / 合并 / 切分 / 保存。"""
import json
import os

import numpy as np

from carroute.data.schema import OPTIONAL_ARRAYS, REQUIRED_ARRAYS, SCHEMA_VERSION


def _meta_path(npz_path):
    base = npz_path[:-4] if npz_path.endswith(".npz") else npz_path
    return base + ".meta.json"


class TransitionDataset:
    def __init__(self, arrays=None, meta=None):
        self.arrays = dict(arrays or {})
        self.meta = dict(meta or {})

    @property
    def n(self):
        a = self.arrays.get("action")
        return 0 if a is None else len(a)

    @classmethod
    def load(cls, path):
        """加载 npz（必需字段必须存在）+ 同名 meta.json（可选）。旧 npz 无 meta 也能读。"""
        d = np.load(path, allow_pickle=False)
        arrays = {}
        for k in REQUIRED_ARRAYS:
            if k not in d:
                raise KeyError(f"数据集缺少必需数组 '{k}': {path}")
            arrays[k] = d[k]
        for k in OPTIONAL_ARRAYS:
            if k in d:
                arrays[k] = d[k]
        meta = {}
        if os.path.exists(_meta_path(path)):
            with open(_meta_path(path), encoding="utf-8") as f:
                meta = json.load(f)
        return cls(arrays, meta)

    @classmethod
    def merge(cls, datasets):
        """合并多个数据集：必需字段必须全有；可选字段仅当全有时保留。"""
        dsets = list(datasets)
        arrays = {}
        for k in REQUIRED_ARRAYS:
            arrays[k] = np.concatenate([d.arrays[k] for d in dsets], axis=0)
        for k in OPTIONAL_ARRAYS:
            if all(k in d.arrays for d in dsets):
                arrays[k] = np.concatenate([d.arrays[k] for d in dsets], axis=0)
        meta = {
            "schema_version": SCHEMA_VERSION,
            "transitions": len(arrays["action"]),
            "sources": [d.meta.get("source", "?") for d in dsets],
        }
        return cls(arrays, meta)

    def train_val_split(self, val_frac=0.1, seed=0):
        n = self.n
        n_val = max(1, int(n * val_frac))
        idx = np.random.default_rng(seed).permutation(n)
        val_idx, train_idx = idx[:n_val], idx[n_val:]

        def _take(ids):
            return {k: v[ids] for k, v in self.arrays.items()}

        return (type(self)(_take(train_idx), dict(self.meta)),
                type(self)(_take(val_idx), dict(self.meta)))

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **self.arrays)
        self.meta.setdefault("schema_version", SCHEMA_VERSION)
        self.meta.setdefault("transitions", self.n)
        with open(_meta_path(path), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        return path


def load_torch_tensors(path):
    """加载 npz 的 bev/state/action 为 float32 torch 张量（BC 用）。"""
    import torch

    d = TransitionDataset.load(path).arrays
    return (torch.from_numpy(d["bev"].astype(np.float32)),
            torch.from_numpy(d["state"].astype(np.float32)),
            torch.from_numpy(d["action"].astype(np.float32)))
