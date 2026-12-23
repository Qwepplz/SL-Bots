import json
from collections import Counter

import pyarrow.ipc as ipc

from .contract import read
from .extract import cached_events, replay_identity
from .map_index import sha

RATE = 128
SITES = {"BombsiteA": "A", "BombsiteB": "B"}


def align(logs, rounds):
    if not logs or len(logs) != len(rounds):
        raise ValueError("different number of complete rounds")
    offset = logs[0]["start"] - rounds[0]["start"]
    for log, replay in zip(logs, rounds):
        if (log["winner"] != replay["winner"] or log["start"] != replay["start"] + offset
                or log["end"] + 1 != replay["end"] + offset):
            raise ValueError("replay and rollout disagree")
    return offset


def observe_entry(out, tick, players):
    alive = [p for p in players if p["team"] == 2 and p["is_alive"]]
    counts = Counter(SITES.get(p["last_place_name"]) for p in alive)
    for p in alive:
        site = SITES.get(p["last_place_name"])
        if not site:
            continue
        out.setdefault("first", site)
        if not any(w["name"] == "C4" for w in p["weapons"]):
            continue
        if "entry" not in out:
            out.update(entry=tick, site=site, alone=len(alive) == 1)
        if counts[site] > 1:
            out["paired"].setdefault(site, tick)


def shape(out, side, zone, tick):
    sign = 1 if side == 2 else -1
    reward = 1.0 if side == out["winner"] else -1.0
    if tick < out.get("plant", -1):
        reward += sign * 0.30
    if tick <= out.get("entry", -1) and not out["alone"]:
        paired = out["paired"].get(out["site"])
        supported = paired is not None and paired - out["entry"] <= 5 * RATE
        reward += sign * (0.20 if supported else -0.15)
    if side == 2 and zone in (14, 15):
        arrival = out["paired"].get("AB"[zone - 14])
        if arrival is not None and tick < arrival <= tick + 20 * RATE:
            reward += 0.15 * (1 - (arrival - tick) / (20 * RATE))
        elif tick + 20 * RATE <= min(out["end"], out.get("plant", out["end"])):
            reward -= 0.05
    return reward


def record_kill(out, seats, tick, event):
    killer = (event.get("killer") or {}).get("name")
    victim = (event.get("victim") or {}).get("name")
    if killer not in seats or victim not in seats or seats[killer] == seats[victim]:
        return
    history = out.setdefault("kills", [])
    for when, enemy, ally in reversed(history):
        if tick-when > 5*RATE:
            break
        if enemy == victim and ally != killer and seats[ally] == seats[killer]:
            out.setdefault("trades", []).append([when, tick, seats[killer]])
            break
    history.append((tick, killer, victim))


def coordination(out, side, zone, tick):
    reward = shape(out, side, zone, tick)
    entry = out.get("entry", -1)
    if tick <= entry <= tick+10*RATE and not out["alone"]:
        paired = out["paired"].get(out["site"])
        if paired is not None and 0 <= paired-entry <= 5*RATE:
            reward += (.15 if side == 2 else -.15)*(1-(paired-entry)/(5*RATE))
    trade = sum((1 if credited == side else -1)*(1-(end-start)/(6*RATE))
                for start, end, credited in out.get("trades", []) if tick < end <= tick+8*RATE)
    return reward + .15*max(-1., min(1., trade))


def replay_files(replay, roster):
    run = roster.parent.parent
    if run.parent.name != "runs":
        return sha(replay), replay.with_suffix(".arrow"), replay.with_suffix(".jsonl")
    identity = replay_identity(replay)
    baseline = read(run / "inputs/baseline.json")
    if baseline["run_id"] != run.name or baseline["purpose"] != "test_only":
        raise ValueError("invalid replay run")
    return identity, *cached_events(run, baseline, identity, replay=True)


def replay_rounds(replay, roster):
    identity, arrow, event_path = replay_files(replay, roster)
    rounds = []
    current = None
    with event_path.open(encoding="utf8") as events:
        for seq, line in enumerate(events, 1):
            row = json.loads(line)
            if row["match_sha"] != identity or row["event_seq"] != seq:
                raise ValueError("replay identity or event order mismatch")
            kind = row["kind"]
            if kind == "freeze_end":
                current = dict(start=row["tick"], uid=row["round_uid"], paired={})
            elif current and row["round_uid"] == current["uid"]:
                if kind in ("pause", "restore", "switch"):
                    raise ValueError("discontinuous round")
                if kind == "plant":
                    current.update(plant=row["tick"], planted_site=row["site"])
                if kind == "round_end":
                    current.update(end=row["tick"], winner=row["winner"])
                    rounds.append(current)
                    current = None
    seats = {p["botProfileName"]: 2 if team["gameSide"] == "t" else 3
             for team in read(roster) for p in team["participants"]}
    if Counter(seats.values()) != {2: 5, 3: 5}:
        raise ValueError("invalid roster")
    boundaries = {}
    for out in rounds:
        boundaries[out["start"]] = ("round_freezetime_end", None)
        boundaries[out["end"]] = ("round_end", out["winner"])
    reader = ipc.open_file(str(arrow))
    index = 0
    due = 0
    for batch_index in range(reader.num_record_batches):
        batch = reader.get_batch(batch_index)
        for j, tick in enumerate(batch.column(0).to_pylist()):
            if tick in boundaries:
                events = json.loads(batch.column(4)[j].as_py())
                if boundaries.pop(tick) not in [(e["type"], e.get("winner")) for e in events]:
                    raise ValueError("different replay boundaries")
            while index < len(rounds) and tick >= rounds[index]["end"]:
                index += 1
            if index == len(rounds):
                break
            out = rounds[index]
            if tick < out["start"] or tick >= out.get("plant", out["end"]):
                continue
            for event in json.loads(batch.column(4)[j].as_py()):
                if event["type"] == "kill":
                    record_kill(out, seats, tick, event)
            if tick < due:
                continue
            players = json.loads(batch.column(3)[j].as_py())
            if len(players) != 10 or {p["name"]: p["team"] for p in players if p["is_connected"]} != seats:
                raise ValueError("different replay lineup")
            if tick - max(out["start"], due) > 8:
                raise ValueError("missing replay frames")
            out["last_sample"] = tick
            observe_entry(out, tick, players)
            due = tick + 8
    if boundaries:
        raise ValueError("missing replay boundaries")
    for out in rounds:
        if out.get("plant", out["end"]) - out.get("last_sample", -100) > 8:
            raise ValueError("truncated replay")
        del out["last_sample"]
    return rounds
