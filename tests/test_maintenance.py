"""Compare public APIs with frozen outputs from commit 0154dce."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from carroute.common.config import load_config
from carroute.common.geometry import to_ego_frame
from carroute.model.checkpoint import digest, load_actor, save_actor, write_manifest
from carroute.model.registry import build_model
from carroute.model.square import predict
from carroute.planning.square_expert import SquareExpert
from carroute.scenarios.registry import build_scenario
from carroute.simulated.registry import build_env
from carroute.train.registry import build_trainer

BASE = json.loads(Path(__file__).with_name("square_baseline.json").read_text(encoding="utf8"))


def test_published_actions_and_hashes():
    torch.set_num_threads(1)
    cfg = load_config("configs/square.yaml")
    poses = [(0., 0., .03), (6, -.7, -.08), (8, .1, .3), (10, 1.5, .8),
             (11, 5, 1.4), (11, 8, 1.57)]
    for stage, expected in BASE["models"].items():
        path = Path("checkpoints/square") / (stage + ".npz")
        assert digest(path) == expected["sha256"]
        net = load_actor(path)
        rng = np.random.default_rng(721)
        actions = []
        for direction, sign in (("left", 1), ("right", -1)):
            sc = build_scenario(dict(cfg["scenario"], turn_direction=direction))
            for x, y, h in poses:
                edges = [to_ego_frame(sc[k], [x, sign*y], sign*h)
                         for k in ("left_edge", "right_edge")]
                actions.append(predict(net, *(e + rng.normal(0, .05, e.shape) for e in edges)))
        np.testing.assert_allclose(actions, expected["actions"], atol=1e-6, rtol=0)


def test_frozen_rollouts():
    # The old generic BEV backend used nominal dimensions even with square.yaml.
    for backend, profile in (("kinematic", "eval"), ("square", "square")):
        cfg = load_config(f"configs/{profile}.yaml")
        env = build_env(cfg, backend)
        expert = SquareExpert(cfg) if backend == "square" else None
        env.reset(seed=251)
        rows = []
        for i in range(80):
            action = [expert(env.pose)] if expert else env.expert_action()
            obs, reward, done, truncated, _ = env.step(action)
            if i in (0, 9, 29, 49, 79) or done or truncated:
                rows.append([i, *action, reward, *(obs if expert else obs["state"])])
            if done or truncated:
                break
        env.close()
        np.testing.assert_allclose(rows, BASE[backend], atol=1e-6, rtol=0)


def test_expert_exit_preview():
    expert = SquareExpert(load_config("configs/square.yaml"))
    action = expert([-.03807238, 5.26938582, 1.46214688])
    assert abs(action - .4796118247821529) < 1e-7


def test_direction_override_does_not_mutate_configuration():
    cfg = load_config("configs/square.yaml")
    saved = copy.deepcopy(cfg)
    env = build_env(cfg, "kinematic")
    for turn in ("right", "left"):
        env.reset(seed=31, options={"direction": turn})
        assert env.direction == turn and env.steps == 0
        assert env.speed() == 0.
        rows = env.cone_rows(np.random.default_rng(0), 0.)
        assert sum(map(len, rows)) == len(env.cones)
        env.step(env.with_speed_control(0.))
        assert env.steps == 1
    assert cfg == saved


def test_vehicle_and_square_geometry_are_separate():
    cfg = load_config("configs/square.yaml")
    surrogate = build_env(cfg, "square")
    route = build_env(cfg, "kinematic")
    assert surrogate.vehicle == route.vehicle
    assert route.wheelbase == 3.0 and route.vehicle.half_width == 1.082
    assert route.collision_dist == 1.2
    assert surrogate.dynamics["cone_radius"] == .44
    assert load_config("configs/eval.yaml")["vehicle"] == {"type": "model3"}


def test_straight_and_vehicle_examples():
    for profile, wheelbase in (("straight", 2.5), ("audi_offline", 2.6), ("custom_vehicle", 3.)):
        cfg = load_config(f"configs/examples/{profile}.yaml")
        env = build_env(cfg)
        env.reset(seed=0)
        assert env.direction == "straight" and env.wheelbase == wheelbase
        assert np.all(env.path[:, 1] == 0) and env.goal == 16.
        for _ in range(env.max_steps):
            _, _, done, truncated, info = env.step(env.expert_action())
            if done or truncated:
                break
        assert info["success"], info


def test_profile_cycle():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "cycle.yaml"
        path.write_text("include: [cycle.yaml]", encoding="utf8")
        with np.testing.assert_raises(ValueError):
            load_config(path)


def test_alternate_network_export_and_damage_detection():
    cfg = load_config("configs/examples/square_small.yaml")
    assert build_trainer("square", cfg).name == "square"
    model = build_model("square", cfg)
    assert model.hidden == (32, 16)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name in ("bc.npz", "ppo.npz"):
            save_actor(model, root / name)
        write_manifest(root, cfg)
        path = root / "ppo.npz"
        assert torch.equal(model(torch.eye(3)), load_actor(path)(torch.eye(3)))
        path.write_bytes(path.read_bytes() + b"modified")
        with np.testing.assert_raises(ValueError):
            load_actor(path)
