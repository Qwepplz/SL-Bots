import json
from pathlib import Path
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .contract import local, read, save
from .dataset import sample_frames
from .extract import cached_events
from .manifest import verified_split
from .map_index import apply_nav_places, distances, load_map, sha


def windows(frames, events):
    cursor = 0
    active = ready = False
    site, chunk = "", []
    for tick, now, players in frames:
        while cursor < len(events) and events[cursor]["time_s"] <= now:
            event = events[cursor]
            cursor += 1
            kind = event["kind"]
            if kind not in ("round_start", "freeze_end", "pause", "restore", "switch",
                            "round_end", "plant", "defuse", "bomb_explode"):
                continue
            if chunk:
                yield site, chunk
                chunk = []
            if kind == "round_start":
                ready = not event["warmup"]
                uid = event["round_uid"]
                active = False
            elif kind == "freeze_end" and ready:
                active = event["round_uid"] == uid
                ready, site, start = False, "", event["time_s"]
            elif kind == "plant" and active:
                site, start = event.get("site"), event["time_s"]
                active = site in ("A", "B") and event["round_uid"] == uid
            else:
                active = ready = False
        if active and 0 <= now - start < (40 if site else 115):
            if chunk and now - start - chunk[-1][1] > .75:
                yield site, chunk
                chunk = []
            chunk.append((tick, now - start, players))
    if chunk:
        yield site, chunk


def motion(sequence, actor):
    initial = sequence[0][2][actor]
    farthest = 0
    for _, _, players in sequence:
        p = players.get(actor)
        if not p or p["team"] != initial["team"]:
            return None
        farthest = max(farthest, math.dist(initial["pos"], p["pos"]))
    return p["pos"], farthest < 96


def targets(baseline, graph):
    nav = read(local(baseline["graph_path"]))
    apply_nav_places(nav["areas"], local(baseline["nav_path"]).read_bytes())
    points = {a["id"]: a["center"] for a in nav["areas"]}
    reverse = defaultdict(list)
    for edge in nav["edges"]:
        if edge["verified"]:
            src, dst = edge["from"], edge["to"]
            speed = 100 if edge["kind"] == "crouch" else 250
            reverse[dst].append((src, max(1/128, math.dist(points[src], points[dst])/speed)))
    ids, zones = [], []
    for z, anchor in graph["anchors"].items():
        pool = [a["id"] for a in nav["areas"] if a["place"] in graph["zones"][z]
                and a.get("center_standable", True) and a["id"] in graph["eta"][z]
                and a["id"] in reverse and math.dist(points[anchor], a["center"]) < 900]
        chosen = [anchor]
        while len(chosen) < 4 and pool:
            def separation(i):
                return min(math.dist(points[i], points[j]) for j in chosen)
            best = max(pool, key=separation)
            if separation(best) < 110:
                break
            chosen.append(best)
        ids.extend(chosen)
        zones.extend([z] * len(chosen))
    areas = sorted(points)
    table = [distances(reverse, i) for i in ids]
    return dict(areas=areas, targets=ids, zones=zones,
                locations=[points[i] for i in ids], centers=[points[i] for i in areas],
                seconds=[[d.get(i, -1) for d in table] for i in areas],
                sites=[ids.index(graph["anchors"][s]) for s in ("A", "B")])

ZONES = ("A", "B", "ramp", "palace", "stairs", "ct", "connector", "window",
         "short", "mid", "under", "apps", "market", "t")
PARTS = ("train", "validation", "test")


def features(p, site, elapsed, count, rank):
    post = bool(site)
    duration = 40 if post else 115
    x, y, z = p["pos"]
    return np.array([p["team"] == 3, post, site == "A", site == "B",
                     elapsed/duration, (duration-elapsed)/40, not post and elapsed < 10,
                     x/3000, y/3000, z/500, p["health"]/100, p["armor"]/100, p["kit"],
                     "bomb" in p["inventory"], p["moving"], count/5, rank/4,
                     min(1, elapsed/5), *(p["zone"] == zone for zone in ZONES)], np.float32)


def samples(chunk, site, bank):
    centers = np.asarray(bank["centers"])
    locations = np.asarray(bank["locations"])
    seconds = np.asarray(bank["seconds"])
    for j, (tick, elapsed, players) in enumerate(chunk):
        opening = not site and elapsed < 10
        horizon = 14 if opening else (5 if site else 8)
        if j+horizon >= len(chunk):
            continue
        seq = chunk[j:j+horizon+1]
        if abs(seq[-1][1] - elapsed - horizon/2) > .2:
            continue
        for side in (2, 3):
            allies = sorted((p for p in players.values() if p["team"] == side),
                            key=lambda p: (-p["pos"][0], p["actor_id"]))
            if not 1 <= len(allies) <= 5:
                continue
            x = np.zeros((5, 32), np.float32)
            y = np.full((5, 2), -1, np.int16)
            areas = np.full(5, -1, np.int16)
            goals = []
            for i, p in enumerate(allies):
                x[i] = features(p, site, elapsed, len(allies), i)
                result = motion(seq, p["actor_id"])
                if not result or p["c4_busy"]:
                    continue
                end, still = result
                area = np.square(centers-p["pos"]).sum(1).argmin()
                eta = seconds[area]
                legal = eta >= 0
                if not legal.any():
                    continue
                dist = np.square(locations-end).sum(1)
                g = int(np.where(legal, dist, np.inf).argmin())
                if not still and (dist[g] > 550**2 or eta[g] > horizon/2+4):
                    continue
                role = 0 if still else 1
                if not site and x[i, 13]:
                    role = 3
                elif site:
                    s = bank["sites"][site == "B"]
                    delta = math.dist(p["pos"], locations[s])-math.dist(end, locations[s])
                    if side == 3:
                        if elapsed > 21 and delta < -160:
                            role = 5
                        elif delta > 80 or math.dist(end, locations[s]) < 240:
                            role = 4
                    elif not still:
                        role = 2
                elif not still and g//4 in (0, 1, 4, 6, 7, 8, 12):
                    role = 2
                areas[i] = area
                y[i] = [role, 56 if still else g]
                goals.append(g//4)
            if not goals:
                continue
            if site:
                plan = 3 if side == 2 else (5 if (y[:, 0] == 5).sum() > len(goals)/2 else 4)
            else:
                a = sum(z in (0, 2, 3, 4) for z in goals)
                b = sum(z in (1, 8, 11, 12) for z in goals)
                plan = 1 if a > len(goals)/2 else 2 if b > len(goals)/2 else 0
            yield x, y, areas, plan, tick


def extract_one(args):
    run, match = args
    baseline = read(run/"inputs/baseline.json")
    graph = read(run/"derived/map.json")
    bank = read(run/"derived/targets.json")
    arrow, events = cached_events(run, baseline, match)
    with events.open(encoding="utf8") as f:
        timeline = [json.loads(line) for line in f]
    rows = [row for site, chunk in windows(sample_frames(arrow, graph), timeline)
            for row in samples(chunk, site, bank)]
    if not rows:
        raise ValueError(match)
    data = dict(zip(("x", "y", "area", "plan", "tick"), map(np.asarray, zip(*rows))))
    file = run/"derived"/(match+".npz")
    np.savez_compressed(file, **data)
    return match, dict(sha=sha(file), groups=len(rows), post=int((data["plan"] >= 3).sum()))


def prepare(run, workers):
    baseline = read(run/"inputs/baseline.json")
    split = verified_split(run, baseline)
    graph = load_map(baseline)
    bank = targets(baseline, graph)
    if tuple(graph["anchors"]) != ZONES or bank["zones"] != [z for z in ZONES for _ in range(4)]:
        raise ValueError("incompatible target layout")
    save(run/"derived/map.json", graph)
    save(run/"derived/targets.json", bank)
    jobs = [(run, m["match_sha"]) for part in PARTS for m in split[part]]
    matches = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for match, record in pool.map(extract_one, jobs):
            matches[match] = record
            print(len(matches), match[:9], record["groups"], record["post"], flush=True)
    save(run/"inputs/lineage.json", dict(split=split["sha"], matches=matches,
        targets=sha(run/"derived/targets.json"), code=sha(Path(__file__))))
