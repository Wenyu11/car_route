"""统一数据 schema：npz 数组 + 可选 meta.json。

必选数组（loader 必需）：
  bev (N,1,H,W) / state (N,3) / action (N,2)
可选数组（loader 容错，训练可忽略）：
  episode_id (N,) int32 / cone_ego (N,K,2) / done (N,) / reward (N,)
  ts (N,) int64 / next_state (N,3) / next_bev (N,1,H,W)

meta.json（与 npz 同名 + ".meta.json"）：
  {schema_version, source, episodes, transitions, successes, vehicle, scenario, config_hash, created_at}
"""
SCHEMA_VERSION = 2

REQUIRED_ARRAYS = ("bev", "state", "action")

OPTIONAL_ARRAYS = (
    "episode_id", "cone_ego", "done", "reward", "ts", "next_state", "next_bev",
)
