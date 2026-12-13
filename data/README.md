# data/ 数据目录

`DataStore` 的默认根目录（见 `carroute/data/store.py`），运行时自动创建：

```
data/
  raw/
    training/   专家示范（source=training）
    dagger/     DAgger 增广（source=dagger）
    real/       实车数据（source=real）
  processed/    合并后的训练集（combined_train.npz）
  manifest.json 索引（本地路径，不入库）
```

数据文件为 npz + 同名 `.meta.json`（schema v2，见 `carroute/data/schema.py`）。
大数据集不入库，由采集脚本运行时生成；目录结构以本文件为准。
