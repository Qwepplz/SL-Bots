from dataclasses import dataclass

import numpy as np

from .contract import load_schema

SCHEMA = load_schema()


@dataclass
class State96:
    data: dict
    vector: np.ndarray


def encode(values, names):
    result = np.zeros(len(names), dtype=np.float32)
    for i, name in enumerate(names):
        value = values.get(name)
        if value is None:
            continue
        if name in SCHEMA.metadata:
            _, low, high, mask = SCHEMA.metadata[name]
            if not values.get(mask):
                continue
            value = min(high, max(low, value))
        result[i] = value
    return result


def lane(zone):
    if zone in ("A", "ramp", "palace", "stairs"):
        return "a"
    if zone in ("B", "apps", "market"):
        return "b"
    if zone in ("mid", "under", "short", "connector", "window"):
        return "mid"
    return ""


def observe(history, observer, at_tick):
    own = max((r for r in history if r["tick"] <= at_tick and r["actor_id"] == observer),
              key=lambda r: r["tick"], default=None)
    if not own:
        return State96({}, np.zeros(96, dtype=np.float32))
    team = own.get("mode") == "team"
    allies = own.get("allies", [])
    inv = own.get("inventory") or []
    values = {k: own.get(k) for k in ("planted", "eligible", "elapsed", "time_left", "combat",
              "planting", "defusing", "c4_busy", "playback", "paused", "moving")}
    values.update(team_mode=team, personal_mode=not team, t=own["team"] == 2, ct=own["team"] == 3,
                  live=own.get("eligible"), allies_known="allies" in own, ally_count=len(allies),
                  alive_count=len(allies) + int(not team), position_known=own.get("area") is not None,
                  clock_known=own.get("time_left") is not None, prior_known="task" in own,
                  prior_task=bool(own.get("task")))
    if not team:
        values.update(self_known="health" in own, inventory_known=own.get("inventory") is not None,
                      health=own.get("health"), armor=own.get("armor"), kit=own.get("kit"),
                      money=own.get("money"), money_known="money" in own)
        for k in ("smoke", "fire", "flash", "he", "bomb"):
            values[k] = k in inv
    if values["clock_known"]:
        values["early" if own.get("elapsed", 0) < 30 else "middle" if own.get("elapsed", 0) < 75 else "late"] = 1
    contact = own.get("contact")
    if contact:
        when, zone = contact
        age = own["time_s"] - when
        if 0 <= age < 5 and lane(zone):
            values["pressure_" + lane(zone)] = True
            values["pressure_fresh"] = 1 - age / 5
    for ally in allies:
        region = "lane_" + lane(ally["zone"])
        values[region] = values.get(region, 0) + 0.2
        values["at_" + ally["zone"].lower()] = 1
    return State96(own, encode(values, SCHEMA.state_fields))
