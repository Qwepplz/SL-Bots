from dataclasses import dataclass

import numpy as np


@dataclass
class Target:
    positive_mask: np.ndarray
    valid_mask: np.ndarray
    confidence: float
    reason: str


def team_target(snapshot, movement, candidates):
    from .observations import lane

    counts = {"a": 0, "b": 0, "mid": 0}
    for frame in movement:
        for zone in frame["zones"]:
            region = lane(zone)
            if region:
                counts[region] += 1
    a, b, mid = counts.values()
    total = a + b + mid
    if not total:
        return None
    if mid >= max(a, b) and mid * 2 >= total:
        return "mid:mid"
    if max(a, b) * 2 < total or abs(a - b) * 5 < total:
        return "spread"
    site = "A" if a > b else "B"
    if snapshot["team"] == 3:
        return "defend:" + site
    rotate = "rotate:" + site
    other = "B" if site == "A" else "A"
    switch = any(p["zone"] == other for p in snapshot["allies"])
    if rotate in candidates.keys and (switch or mid * 5 >= total):
        return rotate
    return "attack:" + site


def label_group(snapshot, candidates, future_events):
    legal = candidates.legal.copy()
    positives = np.zeros_like(legal)
    team = snapshot.get("mode") == "team"
    horizon = 20 if team else 8
    movement = []
    complete = False
    for e in sorted(future_events, key=lambda row: row["dt"]):
        dt = e["dt"]
        if dt <= 0:
            continue
        if e["kind"] in ("pause", "death", "round_end", "restore", "switch"):
            break
        if dt > horizon:
            break
        if e["kind"] == "release" and not team:
            for i, ref in enumerate(candidates.refs):
                positives[i] = bool(legal[i] and e.get("effect") and ref.get("effect") == e["effect"])
            ok = positives.any()
            return Target(positives, legal, float(ok), "effect" if ok else "unmatched_throw")
        if e["kind"] == "position" and dt >= (8 if team else 1):
            movement.append(e)
            complete = dt >= horizon - 0.51
    if not movement:
        return Target(positives, legal, 0, "truncated")
    if team:
        key = team_target(snapshot, movement, candidates)
        for i, candidate in enumerate(candidates.keys):
            positives[i] = legal[i] and candidate == key
        if not positives.any():
            return Target(positives, legal, 0, "uncovered_or_pruned")
        return Target(positives, legal, 0.8 if complete else 0.4, "movement")
    last = movement[-1]
    zone = last["zone"]
    utility = np.array([ref["intent"] == "utility" for ref in candidates.refs], dtype=bool)
    opportunity = bool((utility & legal).any())
    if not complete:
        legal[utility] = False
    for i, ref in enumerate(candidates.refs):
        if not legal[i] or not zone or ref.get("zone") != zone or utility[i]:
            continue
        if ref["intent"] == "rotate" and (last["dt"] < 3 or snapshot.get("zone") == zone):
            continue
        if ref["intent"] == "support" and (last["dt"] < 3 or not last.get("supported")):
            continue
        positives[i] = True
    if not positives.any():
        return Target(positives, legal, 0, "uncovered_or_pruned")
    reason = "declined" if opportunity and complete else "movement"
    return Target(positives, legal, 0.8 if complete else 0.4, reason)
