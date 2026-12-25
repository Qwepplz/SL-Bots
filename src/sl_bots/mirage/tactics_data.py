from collections import defaultdict

import numpy as np

from .movement_data import features

KINDS = ("smoke", "flash", "he", "fire")


def utility_rows(chunk, events, effects, sector):
    releases = defaultdict(list)
    for event in events:
        if event["kind"] == "release":
            releases[event.get("actor_id")].append(event)
    for side in (2, 3):
        for j in range(0, len(chunk), 2):
            tick, elapsed, players = chunk[j]
            allies = sorted((p for p in players.values() if p["team"] == side),
                            key=lambda p: (-p["pos"][0], p["actor_id"]))
            if not 1 <= len(allies) <= 5:
                break
            x = np.zeros((5, 36), np.float32)
            y = np.full((5, 2), -1, np.int16)
            for i, p in enumerate(allies):
                actor = p["actor_id"]
                x[i, :32] = features(p, "", elapsed, len(allies), i)
                x[i, 32:] = [k in p["inventory"] for k in KINDS]
                if p["c4_busy"] or not x[i, 32:].any() or j+4 >= len(chunk):
                    continue
                window = chunk[j:j+5]
                if abs(window[-1][1]-elapsed-2) > .1 or any(
                        actor not in frame or frame[actor]["team"] != side for _, _, frame in window):
                    continue
                rel = next((e for e in releases[actor] if tick < e["tick"] <= tick+256), None)
                if rel is None:
                    y[i, 0] = 0
                    continue
                if not rel["confidence"] or rel["team"] != side:
                    continue
                kind = rel.get("type")
                if kind is None or not x[i, 31+kind]:
                    continue
                y[i, 0] = kind
                effect = effects.get(rel["event_seq"])
                if effect:
                    y[i, 1] = sector(effect["pos"])
            yield side, tick, x, y


def recovery_rows(chunk, events):
    deaths = {(e["tick"], e["actor_id"]) for e in events if e["kind"] == "death"}
    for e in events:
        t = e["tick"]
        if e["kind"] != "drop" or (t, e.get("actor_id")) not in deaths:
            continue
        before = next((f for w, _, f in reversed(chunk) if w < t), None)
        p = (before or {}).get(e["actor_id"])
        if not p or p["team"] != 2 or "bomb" not in p["inventory"]:
            continue
        origin = np.asarray(p["pos"])
        pick = next((q for q in events if q["kind"] == "pickup" and q["tick"] > t), None)
        for tick, elapsed, frame in chunk:
            if tick < t or (pick and tick >= pick["tick"]):
                continue
            future = pick and pick["tick"] <= tick+1024
            if not future and tick+1024 > chunk[-1][0]:
                break
            mates = sorted(i for i, q in frame.items() if q["team"] == 2 and i != e["actor_id"])
            if not 1 <= len(mates) <= 4 or (future and pick["actor_id"] not in mates):
                continue
            dist = [np.linalg.norm(np.asarray(frame[i]["pos"])-origin) for i in mates]
            x = np.zeros((4, 8), np.float32)
            for j, actor in enumerate(mates):
                x[j] = (1, min(dist[j]/2000, 2), (dist[j]-min(dist))/2000,
                        frame[actor]["health"]/100, len(mates)/4, min((tick-t)/1280, 1),
                        min((115-elapsed)/30, 1), sum(d < 700 for d in dist)/4)
            yield t, tick, x, mates.index(pick["actor_id"])+1 if future else 0
