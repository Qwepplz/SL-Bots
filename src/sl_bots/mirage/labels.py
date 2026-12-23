from dataclasses import dataclass

import numpy as np


@dataclass
class Target:
    positive_mask: np.ndarray
    valid_mask: np.ndarray
    confidence: float
    reason: str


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
