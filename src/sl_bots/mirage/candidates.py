import json
from math import ceil, floor
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .observations import SCHEMA, encode


@dataclass
class CandidateSet:
    keys: tuple
    features: np.ndarray
    legal: np.ndarray
    rejected: dict
    refs: tuple


def enumerate_candidates(state, map_index, utility_index):
    d = state.data
    rejected = Counter()
    buckets = defaultdict(list)
    rows = []

    def add(intent, zone="", eta=0, kind="", effect=None):
        key = ":".join(filter(None, (intent, zone, kind, effect)))
        target = "a" if zone in ("A", "palace", "ramp", "stairs") else (
            "b" if zone in ("B", "market", "apps") else "center" if zone in
            ("mid", "window", "connector") else "flank")
        values = {intent: 1, "current": key == d.get("task")}
        if zone:
            values.update({target: 1, "eta": eta, "remaining": remaining - eta,
                           "timing_known": True, "reachable": True, "carrier": "bomb" in inventory,
                           "entry": intent == "attack", "assist": intent == "support",
                           "cover": intent in ("hold", "defend")})
        if kind:
            values.update({kind: 1, "verified": True, "synchronized": True})
        item = (eta, key, values, dict(intent=intent, zone=zone, kind=kind, effect=effect))
        if intent in ("keep", "release"):
            rows.append(item)
        else:
            buckets[intent].append(item)

    if not d.get("eligible") or d.get("planted") or any(d.get(k) for k in ("combat", "c4_busy", "playback", "paused")):
        rejected["ineligible"] += 1
    else:
        inventory = d.get("inventory") or []
        remaining = d.get("time_left") or 0
        occupied = {ally["zone"] for ally in d.get("allies", [])}
        team = d.get("mode") == "team"
        add("spread" if team else "release")
        pivot = bool(occupied & {"mid", "short", "connector", "under"})
        for zone, costs in map_index.get("eta", {}).items():
            if zone in ("t", "ct") or (team and zone not in ("A", "B", "mid")):
                continue
            eta = costs.get(d.get("area"))
            if eta is None or eta > remaining or zone in d.get("blocked", ()):
                rejected["unreachable_or_late"] += 1
                continue
            if zone == "mid":
                intent = "mid"
            elif zone in ("A", "B"):
                intent = "attack" if d["team"] == 2 else "defend"
            else:
                intent = "hold"
            add(intent, zone, eta)
            if zone in occupied and not team:
                add("support", zone, eta)
            if zone in ("A", "B") and zone != d.get("zone") and (
                    not team or (d["team"] == 2 and (pivot or ({"A", "B"} - {zone}) & occupied))):
                add("rotate", zone, eta)
        if not team and not d.get("scoped"):
            for effect, records in utility_index.items():
                choices = []
                for row in records:
                    if row["kind"] not in inventory or row["team"] != d["team"]:
                        continue
                    proof = row["proof"]
                    eta = proof.get("eta_by_area", {}).get(str(d.get("area")))
                    if eta is None or row["path"] in d.get("unavailable", ()):
                        continue
                    delay = sum(proof[k] for k in ("prepare", "playback", "flight"))
                    travel = ceil(128 * eta)
                    arrival = travel + ceil(128 * delay)
                    deadline = floor(128 * proof["window"][1])
                    if arrival + 13 <= deadline <= floor(128 * remaining):
                        choices.append((arrival, travel, row["path"], proof["area"], row["kind"]))
                if choices:
                    _, travel, _, zone, kind = min(choices)
                    add("utility", zone, travel / 128, kind, effect)
        if d.get("task") and any(item[1] == d["task"] for b in buckets.values() for item in b):
            add("keep")
        for bucket in buckets.values():
            bucket.sort(key=lambda row: (row[0], row[1]))
        ordered = [b[i] for i in range(max(map(len, buckets.values()), default=0))
                   for _, b in sorted(buckets.items()) if i < len(b)]
        rejected["pruned"] = max(0, len(rows) + len(ordered) - 32)
        rows.extend(ordered[:32-len(rows)])
    rows.sort(key=lambda item: item[1])
    features = np.array([encode(item[2], SCHEMA.candidate_fields) for item in rows],
                        dtype=np.float32).reshape(-1, 32)
    return CandidateSet(tuple(item[1] for item in rows), features, np.ones(len(rows), dtype=bool),
                        dict(rejected), tuple(item[3] for item in rows))


def write_input_cases(groups, path):
    with path.open("x", encoding="utf8") as out:
        for state, group in groups:
            out.write(json.dumps(dict(state=state.vector.tolist(), keys=group.keys,
                                      candidates=group.features.tolist(), legal=group.legal.tolist()),
                                 allow_nan=False) + "\n")
