import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .contract import local, read, save
from .manifest import verified_split
from .map_index import load_map, sha


@dataclass
class UtilityIndex:
    effects: dict
    reasons: Counter


def entries(baseline):
    root = local(baseline["rec_root"]).resolve()
    for directory in baseline["catalog_roots"]:
        path = local(directory) / "de_mirage.txt"
        if sha(path) != baseline["source_hashes"][directory + "/de_mirage.txt"]:
            raise ValueError("catalog drift")
        content = path.read_text(encoding="utf-8-sig")
        for key, body in re.findall(r'^    "([^"]+)"\s*\{(.*?)^    \}', content, re.M | re.S):
            row = dict(re.findall(r'^      "(\w+)"\s+"([^"]*)"', body, re.M))
            if row.get("enabled") != "1" or row.get("weapon_group") != "grenade":
                continue
            rec = (root / row["path"].removeprefix("botmimic/")).resolve()
            if not rec.is_relative_to(root) or rec.suffix.lower() != ".rec":
                raise ValueError("invalid REC path")
            actual = sha(rec) if rec.is_file() else None
            expected = row.get("quality_rec_sha256", row.get("rec_sha256"))
            yield dict(catalog=path.parent.name, variant=key, path=row["path"], sha=actual,
                       source=row.get("round_uid", "").split("/")[0] or None,
                       team=int(row["team"]), kind=row["kind"], enabled=True,
                       drift=bool(expected and expected != actual),
                       start=list(map(float, row["origin"].split())),
                       target=list(map(float, row.get("target_center", "").split())))


def index_catalog(entries, map_index, split, evidence):
    effects, reasons = defaultdict(list), Counter()
    contaminated = {r["sha"] for r in entries if r["source"] not in split}
    for row in entries:
        h = row["sha"]
        proof = evidence.get(h, {})
        if not row["enabled"] or not h or row.get("drift"):
            reason = "missing_or_drift"
        elif not row["source"]:
            reason = "unknown_source"
        elif h in contaminated:
            reason = "heldout_or_copy"
        elif not proof.get("training_only"):
            reason = "selection_unverified"
        elif not proof.get("playable") or not proof.get("verified") or not proof.get("coverage"):
            reason = "effect_unverified"
        elif proof.get("map_hash") != map_index["bsp_sha256"]:
            reason = "wrong_map"
        elif any(proof.get(k) is None or not math.isfinite(proof[k]) or proof[k] < 0
                 for k in ("prepare", "playback", "flight")):
            reason = "no_timing"
        else:
            key = json.dumps([proof["map_hash"], row["team"], row["kind"], proof["area"],
                              proof["floor"], proof["channel"], proof["coverage"], proof["window"]])
            effects[key].append(dict(row, proof=proof))
            continue
        reasons[reason] += 1
    return UtilityIndex(dict(effects), reasons)


def index(run, baseline):
    rows = list(entries(baseline))
    if not rows:
        raise ValueError("empty catalogs")
    graph = load_map(baseline)
    training = {m["match_sha"] for m in verified_split(run, baseline)["train"]}
    path = run / "inputs/calibration.json"
    evidence = read(path) if path.exists() else {}
    idx = index_catalog(rows, graph, training, evidence)
    report = dict(declared=len(rows), paths=len({r["path"] for r in rows}),
                  readable=sum(bool(r["sha"]) for r in rows), drift=sum(r["drift"] for r in rows),
                  kinds=Counter(r["kind"] for r in rows), teams=Counter(r["team"] for r in rows),
                  sources=Counter(r["source"] or "unknown" for r in rows),
                  playable=sum(bool(evidence.get(r["sha"], {}).get("playable")) for r in rows),
                  verified=sum(bool(evidence.get(r["sha"], {}).get("verified")) for r in rows),
                  synchronized=sum(map(len, idx.effects.values())), excluded=idx.reasons,
                  map_verified=graph["verified"], bsp_expected=graph["bsp_sha256"],
                  nav=graph["nav_sha256"])
    print(report)
    save(run / "checks/catalog.json", dict(report, records=rows))
    save(run / "derived/map.json", graph)
    save(run / "derived/utility.json", idx.effects)
    if graph["verified"]:
        from .export import map_bytes, utility_bytes
        for name, raw in (("map", map_bytes(graph)), ("utility", utility_bytes(idx.effects, graph))):
            path = run / "derived" / (name + ".bin")
            if path.exists() and path.read_bytes() != raw:
                raise ValueError("index drift")
            if not path.exists():
                with path.open("xb") as out:
                    out.write(raw)
