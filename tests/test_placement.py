"""Map and origin selection does not need a running CARLA instance."""
from types import SimpleNamespace as Node
from unittest import TestCase

from carroute.common.config import load_config
from carroute.simulated.placement import placement


def select(name, profile="real", **options):
    cfg = load_config(f"configs/{profile}.yaml")
    return placement(Node(name=name), dict(cfg["carla"], **options), cfg["scenario"], Node)


def test_presets_use_active_map_and_keep_old_town04_site():
    origin, source = select("Carla/Maps/Town04")
    assert source == "preset" and origin == dict(x=202., y=237., z=0., yaw=90.)
    origin, source = select("/Game/Carla/Maps/Town10HD_Opt.Town10HD_Opt", town="town10hd opt")
    assert source == "preset" and origin == dict(x=-59.5, y=-15., z=0., yaw=0.)
    assert select("Town10HD_Opt", town="Town10HD_Opt")[0] == origin
    assert select("Town10HD")[0] == origin


def test_town_pin_checks_exact_map_even_with_an_origin():
    for name in ("Town04", "Town10HD"):
        with TestCase().assertRaisesRegex(ValueError, "expected Town10HD_Opt"):
            select(name, town="Town10HD_Opt", spawn_origin=dict(x=1., y=0.))


def test_custom_origin_and_invalid_settings():
    origin, source = select("Town10HD_Opt", spawn_origin=dict(x=1., y=2., z=14., yaw=70.))
    assert source == "explicit" and origin == dict(x=1., y=2., z=14., yaw=70.)
    with TestCase().assertRaisesRegex(ValueError, "finite"):
        select("Town04", spawn_origin=dict(x=float("nan"), y=2.))


def test_auto_junction_checks_both_exits_and_converts_axes():
    cfg = load_config("configs/real.yaml")
    box = Node(extent=Node(x=14., y=12.), location=Node(x=8., y=9., z=7.5))
    wp = Node(is_junction=True, junction_id=42, get_junction=lambda: Node(bounding_box=box),
              transform=Node(rotation=Node(yaw=90.), location=box.location))
    probes = []

    def at(location, project_to_road):
        assert not project_to_road
        probes.append(location)
        return wp

    town = Node(name="Unseen", get_topology=lambda: [(wp, wp)], get_waypoint=at)
    origin, source = placement(town, cfg["carla"], cfg["scenario"], Node)
    assert source == "junction 42"
    assert abs(origin["x"] - 8.) < 1e-5 and origin["y"] == 2.5
    assert origin["yaw"] == -90. and origin["z"] == 7.5
    assert min(p.x for p in probes) <= -2 and max(p.x for p in probes) >= 18
    wp.transform.location = Node(z=5.)
    with TestCase().assertRaisesRegex(ValueError, "spawn_origin"):
        placement(town, cfg["carla"], cfg["scenario"], Node)
