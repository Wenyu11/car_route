"""Named, immutable vehicle/scenario configurations for the local Studio."""
from copy import deepcopy
from hashlib import sha256
import json
from threading import RLock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from carroute.common.config import load_config
from carroute.scenarios.registry import DEFAULT_SCENARIO, SCENARIOS, expert_frames, resolve
from carroute.simulated.four_wheel import FourWheelSteering, WHEELS
from carroute.studio.library import Library, REPO, identifier, read, write
from carroute.studio.workflow import Workflow


class Dimensions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    length: float = Field(gt=0, le=20)
    width: float = Field(gt=0, le=6)
    height: float = Field(gt=0, le=6)
    wheelbase: float = Field(gt=0, le=15)
    front_track: float = Field(gt=0, le=6)
    rear_track: float = Field(gt=0, le=6)
    rear_overhang: float = Field(gt=0, le=6)


class Steering(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    min_deg: float = Field(gt=-90, lt=0)
    max_deg: float = Field(gt=0, lt=90)
    rate_deg_s: float = Field(gt=0, le=720)


class Corner(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: str = Field(DEFAULT_SCENARIO, json_schema_extra={"enum": list(SCENARIOS)})
    inner_length: tuple[float, float]
    width: tuple[float, float]
    spacing: float = Field(ge=.2, le=3)
    exit_len: float = Field(ge=5, le=30)
    speed: float = Field(ge=.5, le=3)
    cone_radius: float = Field(gt=0, le=1)
    noise_std: float = Field(ge=0, le=1)
    dropout: float = Field(ge=0, lt=1)
    start_jitter: float = Field(ge=0, le=1)
    history_before_entry: int = Field(ge=0, le=30)
    prediction_weight: float = Field(ge=0, le=10)


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(max_length=60)
    mode: Literal["front", "four"]
    dimensions: Dimensions
    steering: dict[str, Steering]
    scene: Corner

    def build(self, base):
        cfg = deepcopy(base)
        sc = self.scene
        if not (0 < sc.inner_length[0] <= sc.inner_length[1] <= 30
                and 0 < sc.width[0] <= sc.width[1] <= 15 and sc.width[1]/2 < sc.exit_len):
            raise ValueError("请检查入口长度、走廊宽度范围及出口长度")
        vehicle = self.dimensions.model_dump()
        if self.mode == "front":
            vehicle["front_only"] = True
        vehicle["steering"] = {k: limit.model_dump() for k, limit in self.steering.items()}
        try:
            car = FourWheelSteering.from_config(vehicle)
            for side in (1, -1):
                lock = car.lock(side)
                if abs(lock.yaw)*sc.speed*50 < 1.57:
                    raise ValueError("Unreachable turn within the episode")
        except ValueError as exc:
            raise ValueError("检查前后悬、轮距和转角限制，车辆须能在 50 秒仿真内转过直角") from exc
        cfg["vehicle"] = vehicle
        scene = sc.model_dump(mode="json", exclude={"width", "kind"})
        # Keep the original default profile fingerprint and its stored batches.
        if sc.kind != DEFAULT_SCENARIO:
            scene["kind"] = sc.kind
        scene.update(half_width=[w/2 for w in sc.width], spacing=[sc.spacing]*2,
                     entry_len=max(sc.inner_length)+max(sc.width)/2)
        cfg["scenario"] = scene
        resolve(cfg)
        return cfg


def mode(cfg):
    car = cfg["vehicle"]
    if "steering" not in car:
        return "reference"
    return "front" if car.get("front_only") else "four"


def form(cfg, name):
    vehicle, sc = cfg["vehicle"], cfg["scenario"]
    if mode(cfg) == "reference":
        return None
    return dict(name=name, mode=mode(cfg),
                dimensions={k: vehicle[k] for k in Dimensions.model_fields},
                steering=vehicle["steering"],
                scene={**{k: sc[k] for k in Corner.model_fields if k not in ("width", "spacing", "kind")},
                       "kind": resolve(cfg).kind,
                       "width": [2*w for w in sc["half_width"]], "spacing": sc["spacing"][0]})


def check_expert(cfg):
    """Check both directions on one layout, without modifying the active dataset."""
    results = []
    for sign in (1, -1):
        try:
            frames = len(expert_frames(cfg, 92000, replay_side=sign))
            results.append(dict(ok=True, frames=frames))
        except ValueError as exc:
            message = "示范碰桶" if "Collision" in str(exc) else "无法完成转向或驶出"
            results.append(dict(ok=False, message=message))
    return results


class Profiles:
    def __init__(self, config, drives, root, epochs, reports, port):
        self.root = root.resolve()
        self.epochs, self.port = epochs, port
        self.lock = RLock()
        self.folder = self.root / "profiles"
        self.base = load_config(REPO / "configs/four_wheel.yaml")
        self.items = {}
        self.opened = {}
        key = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
        self.default = self.add(key, "启动配置", config)
        self.opened[self.default] = Workflow(Library(config, drives, root), epochs, reports, port)
        four = deepcopy(self.base)
        self.add("four", "5380 · 四轮独立转向", four)
        front = deepcopy(four)
        front["vehicle"].update(front_only=True,
                                steering={k: four["vehicle"]["steering"][k] for k in WHEELS[:2]})
        self.add("front", "5380 · 仅前轮 · 原始窄弯", front)
        wide = deepcopy(front)
        wide["scenario"].update(inner_length=[7.5]*2, half_width=[4.2]*2, entry_len=11.7, exit_len=14.)
        self.add("wide", "5380 · 仅前轮 · 宽场地示例", wide)
        for file in sorted(self.folder.glob("*.json")):
            stored = read(file)
            self.add(file.stem, stored["name"], stored["config"])

    def add(self, key, name, cfg):
        for existing, item in self.items.items():
            if item["cfg"] == cfg:
                if existing == self.default and key in ("four", "front", "wide"):
                    item["name"] = name
                return existing
        self.items[key] = dict(name=name, cfg=cfg)
        return key

    def listings(self):
        with self.lock:
            return [dict(id=k, name=item["name"], mode=mode(item["cfg"]),
                         form=form(item["cfg"], item["name"])) for k, item in self.items.items()]

    def save(self, spec, *, reuse=False):
        name = spec.name.strip()
        if not name:
            raise ValueError("请填写方案名称")
        config = spec.build(self.base)
        with self.lock:
            for key, entry in self.items.items():
                if reuse and entry["cfg"] == config:
                    return {"id": key}
                if entry["name"] == name:
                    raise ValueError("方案名称已使用，请更换名称")
                if entry["cfg"] == config:
                    raise ValueError("参数与已有方案相同，请直接选择该方案")
            key = identifier()
            write(self.folder / (key+".json"), dict(name=name, config=config))
            self.add(key, name, config)
            return {"id": key}

    def resolve(self, key):
        key = key or self.default
        with self.lock:
            if key not in self.items:
                raise ValueError("方案不存在，请返回默认工作区")
            if key not in self.opened:
                lib = Library(self.items[key]["cfg"], {}, self.root / "variants" / key)
                self.opened[key] = Workflow(lib, self.epochs, (), self.port)
            self.opened[key].profile_id = key
            return self.opened[key]

    def start(self, flow, **options):
        with self.lock:
            if any(x.job["status"] == "running" for x in self.opened.values()):
                raise ValueError("已有任务运行中，请先等待该任务结束")
            return flow.start(**options)
