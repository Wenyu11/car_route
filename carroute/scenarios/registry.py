"""Course builders return the same geometry contract for all route backends."""
from carroute.scenarios.square_turn import build_scenario as square_turn
from carroute.scenarios.straight import build_straight

BUILDERS = {"square_turn": square_turn, "straight": build_straight}


def build_scenario(config):
    name = config.get("type", "square_turn")
    if name not in BUILDERS:
        raise ValueError(f"Unknown scenario {name!r}, available: {sorted(BUILDERS)}")
    return BUILDERS[name](config)
