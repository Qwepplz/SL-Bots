import bisect
import json
from collections import defaultdict

import numpy as np
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

from .contract import read
from .extract import cache_dir, cached_events
from .manifest import verified_split
from .map_index import sha
from .observations import lane

PLANS = ("attack:A", "attack:B", "mid:mid", "spread", "rotate:A", "rotate:B")
GOALS = ("A", "B", "ramp", "palace", "stairs", "connector", "window", "short", "mid", "under", "apps", "market")
ROLES = ("carrier", "entry", "support", "flank", "utility")
LANES = ("a", "b", "mid")


def seat(p, zone, spawn, elapsed, contact):
    x = np.zeros(32, np.float32)
    weapons = p["weapons"] or []
    inventory = {w["name"] for w in weapons}
    x[:2] = 1, p["team"] == 2
    x[2:5] = np.asarray(p["position"]) / 3000
    x[5:7] = np.asarray(p["velocity"][:2]) / 300
    x[7:12] = p["health"]/100, p["armor"]/100, p["money"]/16000, "C4" in inventory, p["has_defuse_kit"]
    x[12:16] = ("Smoke Grenade" in inventory, "Flashbang" in inventory,
                bool({"Incendiary Grenade", "Molotov"} & inventory), "HE Grenade" in inventory)
    x[16] = any(w["equipment_class"] in ("2", "3", "4") for w in weapons)
    x[17] = elapsed / 115
    region = lane(zone)
    if region:
        x[18+LANES.index(region)] = 1
    if contact and 0 <= elapsed-contact[0] < 5:
        x[21+LANES.index(contact[1])] = 1-(elapsed-contact[0])/5
    x[24:26] = zone == "A", zone == "B"
    x[26:29] = np.asarray(spawn)/3000
    return x


def targets(actor, frames, carrier, threw, plan):
    path = []
    for now, zones in frames:
        if actor not in zones or (path and now-path[-1][0] > 1.2):
            break
        path.append((now, zones[actor]))
    if not path or path[-1][0]-path[0][0] < 2:
        return -1, -1
    dest = path[-1][1]
    goal = GOALS.index(dest) if dest in GOALS and dest != path[0][1] else len(GOALS)
    role = 2
    if carrier:
        role = 0
    elif threw:
        role = 4
    elif plan in (0, 1, 4, 5) and lane(dest) in ("a", "b") and lane(dest) != LANES[plan % 2]:
        role = 3
    else:
        for _, zones in frames[:len(path)]:
            if zones[actor] in ("A", "B"):
                if sum(z == zones[actor] for z in zones.values()) == 1:
                    role = 1
                break
    return role, goal


def games(src, key, split, graph, arrow, events):
    columns = ["source_tick", "time_s", "round_uid", "team", "keys", "legal", "positive", "confidence", "state"]
    team_rows = pq.read_table(src/f"derived/groups/{split}/{key}.parquet", columns=columns,
                              filters=[("mode", "=", "team")]).to_pylist()
    wanted = defaultdict(list)
    for row in team_rows:
        wanted[row["source_tick"]].append(row)
    names = {name: z for z, aliases in graph["zones"].items() for name in aliases}
    contacts, throws = defaultdict(list), defaultdict(list)
    for event in map(json.loads, events.read_text(encoding="utf8").splitlines()):
        if event["match_sha"] != key:
            raise ValueError("different source")
        uid = event["round_uid"]
        if event["kind"] == "contact":
            region = lane(names.get(event["place"], ""))
            if region:
                contacts[uid, event["team"]].append((event["time_s"], region))
        elif event["kind"] == "release":
            throws[uid, event.get("actor_id")].append(event["time_s"])
    sequences = defaultdict(list)
    batches = ipc.open_file(str(arrow))
    for i in range(batches.num_record_batches):
        b = batches.get_batch(i)
        for j, tick in enumerate(b.column(0).to_pylist()):
            if tick not in wanted:
                continue
            players = json.loads(b.column(3)[j].as_py())
            for row in wanted.pop(tick):
                team = row["team"]
                roster = {p["entity_id"]: p for p in players if p["team"] == team and p["is_connected"] and p["is_alive"]}
                if not 1 <= len(roster) <= 5:
                    raise ValueError("bad roster")
                if abs(row["time_s"]-b.column(1)[j].as_py()) > .001:
                    raise ValueError("source time drift")
                zones = {k: names.get(v["last_place_name"], "") for k, v in roster.items()}
                sequences[row["round_uid"], team].append((row, roster, zones))
    if wanted:
        raise ValueError("missing source ticks")
    for (uid, team), data in sequences.items():
        spawn = {}
        part = []
        for i, (row, roster, zones) in enumerate(data):
            now, elapsed = row["time_s"], row["state"][9]
            if i and now-data[i-1][0]["time_s"] > 1.2:
                yield part
                part = []
            keys = [k.replace("defend:", "attack:") for k in row["keys"]]
            legal = np.zeros(len(PLANS), bool)
            for key, ok in zip(keys, row["legal"]):
                if ok:
                    legal[PLANS.index(key)] = True
            pos = [k for k, selected in zip(keys, row["positive"]) if selected]
            plan = PLANS.index(pos[0]) if pos and row["confidence"] else -1
            history = contacts[uid, team]
            idx = bisect.bisect_right(history, (now, "z"))
            contact = (elapsed + history[idx-1][0] - now, history[idx-1][1]) if idx else None
            future = [(r["time_s"], z) for r, _, z in data[i:i+7] if r["time_s"]-now <= 6.1]
            x = np.zeros((5, 32), np.float32)
            labels = np.full((5, 2), -1, np.int64)
            for slot, (actor, p) in enumerate(sorted(roster.items())):
                x[slot] = seat(p, zones[actor], spawn.setdefault(actor, p["position"]), elapsed, contact)
                threw = any(now < when <= future[-1][0] for when in throws[uid, actor])
                labels[slot] = targets(actor, future, x[slot, 10], threw, plan)
            x[:, 29:] = x[:, 0:1] * x[:, 18:21].sum(0)/5
            part.append((x, plan, labels, legal, row["source_tick"]))
        if part:
            yield part


def prepare(run):
    lineage = read(run/"inputs/lineage.json")
    src = run.parent/lineage["source"]
    graph = read(run/"derived/map.json")
    baseline = read(run/"inputs/baseline.json")
    split = verified_split(run, baseline)
    if split != read(src/"inputs/split.json") or sha(run/"derived/map.json") != sha(src/"derived/map.json"):
        raise ValueError("source drift")
    for partition in ("train", "validation", "test"):
        sequences = []
        for match in split[partition]:
            key = match["match_sha"]
            path = f"derived/groups/{partition}/{key}.parquet"
            files = cached_events(run, baseline, key)
            record = read(cache_dir(run, key)/"source.json")
            if (sha(src/path) != lineage["files"][path]
                    or record["arrow"] != lineage["files"][f"cache/pro/{key}/ticks.arrow"]
                    or record["events"] != lineage["files"][f"cache/pro/{key}/events.jsonl"]):
                raise ValueError("group or event drift")
            sequences.extend(games(src, key, partition, graph, *files))
        lengths = [len(seq) for seq in sequences]
        x, plan, labels, legal, ticks = map(np.stack, zip(*(item for seq in sequences for item in seq)))
        with (run/f"derived/squad-{partition}.npz").open("xb") as stream:
            np.savez(stream, x=x, plan=plan, labels=labels, legal=legal, ticks=ticks, lengths=lengths)
        print(partition, len(lengths), len(x), (plan >= 0).sum(), (labels[:, :, 1] >= 0).sum(), flush=True)
