"""Select a level, map-specific site without loading or changing a CARLA world."""
import math
import re

def map_name(name):
    return str(name).replace("\\", "/").rstrip("/").split("/")[-1].split(".")[0]


def _key(name):
    return re.sub(r"[\s_-]+", "", map_name(name)).casefold()


def _origin(values):
    if not isinstance(values, dict) or not {"x", "y"} <= values.keys():
        raise ValueError("spawn_origin needs planner x, y, ground z and yaw in degrees")
    result = {k: float(values.get(k, 0.)) for k in ("x", "y", "z", "yaw")}
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Origin coordinates must be finite")
    return result


def _select_junction(road_map, scenario, location):
    # Use a shared site for paired left/right turns. Sample both arms and edges
    # in OpenDRIVE. Road membership cannot guarantee absence of dynamic actors.
    entry = scenario["entry_len"]
    end = scenario["exit_len"]
    half = side = scenario["half_width"][1]
    probes = [(x, y) for x in (-2., 0., entry*.33, entry*.66, entry)
              for y in (0., -half, half)]
    probes += [(entry + x, end*i/5) for i in range(-5, 6)
               for x in (0., -side, side)]
    junctions = {}
    for a, b in road_map.get_topology():
        for waypoint in (a, b):
            if waypoint.is_junction and waypoint.junction_id not in junctions:
                box = waypoint.get_junction().bounding_box
                junctions[waypoint.junction_id] = (box, waypoint.transform.rotation.yaw)
    for jid, (box, yaw) in sorted(junctions.items(), key=lambda item: -min(
            item[1][0].extent.x, item[1][0].extent.y)):
        centre = box.location
        if min(box.extent.x, box.extent.y) < half:
            continue
        for angle in (yaw, yaw + 90, yaw + 180, yaw + 270):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            for lateral in (0., 4., -4., 6., -6.):
                x = centre.x - entry*c - lateral*s
                y = centre.y - entry*s + lateral*c
                for dx, dy in probes:
                    p = location(x=x + dx*c - dy*s, y=y + dx*s + dy*c, z=centre.z)
                    w = road_map.get_waypoint(p, project_to_road=False)
                    if w is None or abs(w.transform.location.z - centre.z) > .15:
                        break
                else:
                    return _origin(dict(x=x, y=-y, z=centre.z, yaw=-angle)), f"junction {jid}"
    raise ValueError(f"No level paired-turn site found on {map_name(road_map.name)}. "
                     "Provide carla.spawn_origin on a verified open surface.")


def placement(road_map, settings, scenario, location):
    actual = map_name(road_map.name)
    expected = settings.get("town") or "auto"
    if _key(expected) not in ("auto", _key(actual)):
        raise ValueError(f"CARLA map is {actual}, expected {expected}. "
                         "Use --town auto or start the requested map manually.")
    if settings.get("spawn_origin") is not None:
        return _origin(settings["spawn_origin"]), "explicit"
    for name, values in settings.get("map_origins", {}).items():
        if _key(name) == _key(actual):
            return _origin(values), "preset"
    return _select_junction(road_map, scenario, location)
