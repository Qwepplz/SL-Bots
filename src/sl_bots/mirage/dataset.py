import json
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from .candidates import enumerate_candidates, write_input_cases
from .contract import read, save
from .extract import cached_events
from .manifest import verified_split
from .labels import label_group
from .observations import SCHEMA, observe

WEAPONS = {"Smoke Grenade": "smoke", "Molotov": "fire", "Incendiary Grenade": "fire",
           "Flashbang": "flash", "HE Grenade": "he", "C4": "bomb"}


def sample_frames(path, graph):
    places = {p: z for z, names in graph["zones"].items() for p in names}
    reader = ipc.open_file(str(path))
    due = 0
    for i in range(reader.num_record_batches):
        batch = reader.get_batch(i)
        for j, now in enumerate(batch.column(1).to_pylist()):
            if now < due:
                continue
            due = (int(now * 2) + 1) / 2
            players = {}
            for p in json.loads(batch.column(3)[j].as_py()):
                if not p["is_alive"] or not p["is_connected"] or p["team"] not in (2, 3):
                    continue
                weapons = [WEAPONS[w["name"]] for w in p["weapons"] if w["name"] in WEAPONS]
                players[p["entity_id"]] = dict(
                    team=p["team"], actor_id=p["entity_id"], zone=places.get(p["last_place_name"], ""),
                    health=p["health"], armor=p["armor"], money=p["money"], kit=p["has_defuse_kit"],
                    moving=sum(v*v for v in p["velocity"][:2]) > 40**2,
                    pos=p["position"], scoped=p["is_scoped"], inventory=weapons,
                    c4_busy=p["is_defusing"] or p["is_planting"])
            yield batch.column(0)[j].as_py(), now, players


def snapshots(arrow, events, graph):
    cursor = segment = 0
    live, warmup = False, True
    freeze = planted = None
    contacts = {}
    places = {p: z for z, names in graph["zones"].items() for p in names}
    points = np.array(list(graph["points"].values()), dtype=np.float32)
    ids = list(graph["points"])
    for tick, now, players in sample_frames(arrow, graph):
        while cursor < len(events) and events[cursor]["time_s"] <= now:
            e = events[cursor]
            cursor += 1
            if e["kind"] == "round_start":
                warmup, planted, live = e["warmup"], None, False
                uid = e["round_uid"]
            elif e["kind"] == "freeze_end" and not warmup:
                freeze, live = e["time_s"], True
                segment += 1
                contacts.clear()
            elif live and e["kind"] == "contact" and e["place"] in places:
                contacts[e["team"]] = (e["time_s"], places[e["place"]])
            elif e["kind"] in ("pause", "round_end", "switch", "restore"):
                live = False
            elif e["kind"] == "plant":
                planted = e["time_s"]
        if not live or planted is not None:
            continue
        elapsed = now - freeze
        remaining = 115 - elapsed
        if remaining <= 0:
            continue
        for side in (2, 3):
            allies = [p for p in players.values() if p["team"] == side and p["zone"]]
            allies.sort(key=lambda a: a["actor_id"])
            if not allies:
                continue
            pos = np.array([p["pos"] for p in allies])
            for p, distances in zip(allies, ((pos[:, None] - points)**2).sum(axis=2)):
                p["area"] = ids[int(distances.argmin())]
            group = list(allies)
            if int(now * 2) % 2 == 0:
                zone = Counter(p["zone"] for p in allies).most_common(1)[0][0]
                leader = next(p for p in allies if p["zone"] == zone)
                group.append(dict(actor_id=-side, team=side, area=leader["area"], zone=zone))
            for p in group:
                yield dict(p, mode="team" if p["actor_id"] < 0 else "personal", tick=tick,
                           eligible=True, contact=contacts.get(side), elapsed=elapsed, time_left=remaining, time_s=now,
                           allies=[{"zone": a["zone"]} for a in allies if p is not a],
                           segment=segment, round_uid=uid, planted=bool(planted))


def groups(arrow, event_path, sha, graph, utilities):
    releases = defaultdict(list)
    with event_path.open(encoding="utf8") as source:
        events = [json.loads(line) for line in source]
    for e in events:
        if e["match_sha"] != sha:
            raise ValueError("different source")
        if e["kind"] == "release":
            releases[e["round_uid"], e.get("actor_id")].append(e)
    for _, frames in groupby(snapshots(arrow, events, graph), key=lambda r: r["segment"]):
        actors = defaultdict(list)
        for frame in frames:
            actors[frame["actor_id"]].append(frame)
        for actor, rows in actors.items():
            for i, row in enumerate(rows):
                state = observe([row], actor, row["tick"])
                candidates = enumerate_candidates(state, graph, utilities)
                if not candidates.keys:
                    continue
                future = []
                prev = row["time_s"]
                for nxt in rows[i+1:i+23]:
                    dt = nxt["time_s"] - row["time_s"]
                    if nxt["time_s"] - prev > (1.2 if actor < 0 else 0.7):
                        break
                    prev = nxt["time_s"]
                    future.append(dict(kind="position", zone=nxt["zone"], dt=dt,
                                       zones=[a["zone"] for a in nxt["allies"]],
                                       supported=any(a["zone"] == nxt["zone"] for a in nxt["allies"])))
                for event in releases[row["round_uid"], actor]:
                    if row["time_s"] < event["time_s"] <= prev:
                        future.append(dict(kind="release", dt=event["time_s"]-row["time_s"],
                                           weapon=WEAPONS.get(event["weapon"], "unknown")))
                target = label_group(row, candidates, future)
                yield state, candidates, dict(
                    match_sha=sha, round_uid=row["round_uid"], mode=row["mode"], actor_id=actor,
                    team=row["team"], source_tick=row["tick"], time_s=row["time_s"], zone=row["zone"],
                    state=state.vector.tolist(), candidates=candidates.features.tolist(),
                    keys=list(candidates.keys), legal=target.valid_mask.tolist(),
                    positive=target.positive_mask.tolist(), confidence=target.confidence,
                    reason=target.reason, pruned=candidates.rejected.get("pruned", 0),
                    throw=next((e["weapon"] for e in future if e["kind"] == "release" and e["dt"] <= 8), ""))


def dataset(run):
    derived = run / "derived"
    baseline = read(run / "inputs/baseline.json")
    graph = read(derived / "map.json")
    utilities = read(derived / "utility.json")
    split = verified_split(run, baseline)
    coverage, cases = {}, []
    weights, moments = Counter(), defaultdict(lambda: np.zeros(3))
    for partition in ("train", "validation", "test"):
        for match in split[partition]:
            sha = match["match_sha"]
            dest = derived / "groups" / partition / (sha + ".parquet")
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                raise FileExistsError(dest)
            counts, batch = Counter(), []
            writer = None
            try:
                files = cached_events(run, baseline, sha)
                for state, group, row in groups(*files, sha, graph, utilities):
                    counts[row["mode"] + "/" + row["reason"]] += 1
                    if row["throw"]:
                        counts["throw/" + row["throw"]] += 1
                    counts["pruned_candidates"] += row["pruned"]
                    if not any(row["legal"]):
                        counts["all_masked"] += 1
                    if partition == "train" and row["confidence"]:
                        if len(cases) < 1200:
                            cases.append((state, group))
                        for key, positive in zip(row["keys"], row["positive"]):
                            if positive:
                                weights[key.split(":")[0]] += 1
                        for names, arr in ((SCHEMA.state_fields, state.vector[None]),
                                           (SCHEMA.candidate_fields, group.features)):
                            for name, (_, _, _, mask) in SCHEMA.metadata.items():
                                if name in names:
                                    x = arr[arr[:, names.index(mask)] > 0, names.index(name)].astype(float)
                                    moments[name] += [len(x), x.sum(), x @ x]
                    batch.append(row)
                    if len(batch) == 512:
                        table = pa.Table.from_pylist(batch)
                        if writer is None:
                            writer = pq.ParquetWriter(dest, table.schema)
                        writer.write_table(table)
                        batch.clear()
                if batch:
                    table = pa.Table.from_pylist(batch)
                    if writer is None:
                        writer = pq.ParquetWriter(dest, table.schema)
                    writer.write_table(table)
            finally:
                if writer:
                    writer.close()
            coverage[sha] = dict(counts)
            print(partition, sha[:8], counts, flush=True)
    stats = {}
    for name, (n, total, sq) in moments.items():
        if n:
            stats[name] = [total/n, max((max(0, sq/n-(total/n)**2))**0.5, 1e-5)]
    save(derived / "stats.json", dict(features=SCHEMA.sha, split=split["sha"], normalization=stats,
         map_verified=graph["verified"], class_weights={k: (sum(weights.values())/v)**0.5 for k,v in weights.items()}))
    save(run / "checks/coverage.json", coverage)
    write_input_cases(cases, run / "checks/inputs.jsonl")
