import hashlib
import json
import struct
import zlib

import numpy as np

from .contract import read, save
from .evaluate import load_frozen, ranking
from .observations import SCHEMA

HEADER = struct.Struct("<5I32s32s32s32s")
LAYERS = ((96, 64), (64, 32), (32, 32), (32, 16), (48, 32), (32, 1))
DIMS = struct.pack("<12I", *(x for pair in LAYERS for x in pair))


def normalize_table(stats):
    rows = []
    for fields in (SCHEMA.state_fields, SCHEMA.candidate_fields):
        for name in fields:
            if name in stats["normalization"]:
                mean, std = stats["normalization"][name]
                rows.append((mean, 1 / std, fields.index(SCHEMA.metadata[name][3])))
            else:
                rows.append((0, 1, -1))
    return np.array(rows, dtype="<f4")


def map_bytes(graph):
    anchors = graph.get("anchors", {})
    expected = "A B ramp palace stairs ct connector window short mid under apps market t".split()
    if anchors and list(anchors) != expected:
        raise ValueError("zone order mismatch")
    points = graph.get("points", {})
    result = bytearray(struct.pack("<2I", len(anchors), len(points)))
    for zone, area in anchors.items():
        result.extend(struct.pack("<16sI", zone.encode(), int(area)))
    for area, xyz in points.items():
        result.extend(struct.pack("<I3f", int(area), *xyz))
        for zone in anchors:
            result.extend(struct.pack("<f", graph["eta"][zone].get(area, -1)))
    return bytes(result)


def utility_bytes(index, graph):
    from math import ceil, floor

    rows = []
    for effect, key in enumerate(sorted(index), 1):
        for record in index[key]:
            proof = record["proof"]
            if not proof.get("eta_by_area"):
                raise ValueError("missing measured route")
            start, end = proof["window"]
            duration = sum(proof[k] for k in ("prepare", "playback", "flight"))
            path, variant = record["path"].encode(), record["variant"].encode()
            if len(path) >= 260 or len(variant) != 34 or not 0 <= start < end or duration <= 0:
                raise ValueError("invalid route")
            for area, eta in proof["eta_by_area"].items():
                if area not in graph["points"] or eta < 0:
                    raise ValueError("unverified NAV area")
                if eta + duration + 0.1 > end:
                    continue
                rows.append((effect, record["team"], ["smoke", "fire", "flash", "he"].index(record["kind"]),
                             list(graph["anchors"]).index(proof["area"]), int(area), ceil(128*eta),
                             ceil(128*duration), ceil(128*start), floor(128*end), variant, path))
    if len(rows) > 800:
        raise ValueError("utility index capacity")
    rows.sort(key=lambda r: (r[4], r[0], r[5]+r[6], r[5], r[-1]))
    return struct.pack("<I", len(rows)) + b"".join(struct.pack("<9i36s260s", *r) for r in rows)


def export_bundle(frozen, stats, map_index, utility_index):
    if not map_index["verified"] or frozen.training:
        raise ValueError("verified map and eval mode required")
    weights = np.concatenate([p.detach().cpu().numpy().ravel() for p in frozen.parameters()]).astype("<f4")
    table = normalize_table(stats)
    if weights.size != 11473 or not np.isfinite(weights).all() or not np.isfinite(table).all():
        raise ValueError("invalid model")
    payloads = dict(model=DIMS + table.tobytes() + weights.tobytes(), map=map_bytes(map_index),
                    utility=utility_bytes(utility_index, map_index))
    identity = bytes.fromhex(SCHEMA.sha + map_index["bsp_sha256"] + map_index["nav_sha256"])
    batch = hashlib.sha256(identity + b"".join(payloads.values())).digest()
    return {name: HEADER.pack(0x31444D53, 1, i, len(data), zlib.crc32(data),
            identity[:32], identity[32:64], identity[64:], batch) + data
            for i, (name, data) in enumerate(payloads.items())}


def load_bundle(bundle, graph):
    buffers = []
    batches = set()
    for index, name in enumerate(("model", "map", "utility")):
        data = bundle[name]
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        magic, v, i, size, crc, schema, bsp, nav, batch = HEADER.unpack_from(data)
        body = data[HEADER.size:]
        if ((magic, v, i, size, crc) != (0x31444D53, 1, index, len(body), zlib.crc32(body))
                or schema.hex() != SCHEMA.sha or bsp.hex() != graph["bsp_sha256"]
                or nav.hex() != graph["nav_sha256"]):
            raise ValueError("invalid asset")
        buffers.append(body)
        batches.add(batch)
    if batches != {hashlib.sha256(schema + bsp + nav + b"".join(buffers)).digest()}:
        raise ValueError("mixed assets")
    if buffers[1] != map_bytes(graph) or not buffers[0].startswith(DIMS):
        raise ValueError("map or dimensions")
    floats = np.frombuffer(buffers[0], "<f4", offset=len(DIMS))
    if floats.size != 384 + 11473 or not np.isfinite(floats).all():
        raise ValueError("payload")
    norm = floats[:384].reshape(128, 3)
    layers, offset = [], 384
    for a, b in LAYERS:
        end = offset+a*b
        layers.append((floats[offset:end].reshape(b, a), floats[end:end+b]))
        offset = end+b

    def apply(x, table):
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite feature")
        masks = table[:, 2].astype(int)
        return np.where((masks < 0) | (x[..., masks] > 0), (x-table[:, 0])*table[:, 1], 0)

    def linear(x, i):
        w, b = layers[i]
        y = x @ w.T + b
        return np.maximum(y, 0) if i != 5 else y

    def score(state, candidates, legal):
        s = linear(linear(apply(state, norm[:96]), 0), 1)
        c = linear(linear(apply(candidates, norm[96:]), 2), 3)
        joint = np.column_stack((np.tile(s, (len(c), 1)), c))
        result = linear(linear(joint, 4), 5).ravel()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite logits")
        return np.where(np.asarray(legal), result, -np.inf)
    return score


def golden_cases(lines):
    rows = [json.loads(line) for line in lines]
    for row in rows:
        if (row["keys"] != sorted(set(row["keys"])) or not 1 <= len(row["keys"]) <= 32
                or len(row["keys"]) != len(row["candidates"]) or len(row["legal"]) != len(row["keys"])):
            raise ValueError("unstable candidate order")
    sample = rows[0]
    for count, masked in ((1, False), (8, False), (32, False), (32, True)):
        state = sample["state"].copy()
        state[9:12] = [180.0, 0.0, 1.0]
        rows.append(dict(state=state, keys=[f"boundary{i:02d}" for i in range(count)],
                         candidates=(sample["candidates"] * count)[:count],
                         legal=[not masked and i % 3 != 1 for i in range(count)]))
    return rows


def export(run):
    import torch
    from .train import normalize

    model, stats, frozen = load_frozen(run)
    graph = read(run / "derived/map.json")
    assets = export_bundle(model, stats, graph, read(run / "derived/utility.json"))
    score = load_bundle(assets, graph)
    cases = (run / "checks/inputs.jsonl").read_text().splitlines()
    if len(cases) < 1000 or not torch.cuda.is_available():
        raise ValueError("GPU and 1000 groups required")
    import copy
    cases = golden_cases(cases)
    gpu = copy.deepcopy(model).cuda()
    golden = bytearray(struct.pack("<I", len(cases)))
    worst = 0
    for row in cases:
        s, c = (np.asarray(row[key], dtype=np.float32) for key in ("state", "candidates"))
        legal = np.asarray(row["legal"])
        result = score(s, c, legal)
        args = [torch.from_numpy(x[None]) for x in (normalize(s.copy(), SCHEMA.state_fields, stats),
                normalize(c.copy(), SCHEMA.candidate_fields, stats), legal)]
        order = ranking(result, legal, row["keys"])
        with torch.no_grad():
            for logits in (model(*args), gpu(*(x.cuda() for x in args))):
                y = logits.cpu().numpy()[0]
                worst = max(worst, float(abs(y[legal] - result[legal]).max(initial=0)))
                if worst > 1e-4 or ranking(y, legal, row["keys"])[:1] != order[:1]:
                    raise ValueError("score mismatch")
        golden.extend(struct.pack("<ii", len(c), order[0] if order else -1))
        golden.extend(s.tobytes() + c.tobytes() + legal.astype("<i4").tobytes() + result.tobytes())
    dest = run / "models/bundle"
    dest.mkdir()
    for name, blob in assets.items():
        (dest / (name + ".bin")).write_bytes(blob)
    (run / "checks/golden.bin").write_bytes(golden)
    save(run / "checks/numerics.json", dict(max_error=worst, model=frozen["model"], groups=len(cases),
         golden=hashlib.sha256(golden).hexdigest(), real_groups=len(cases)-4,
         assets={name + ".bin": hashlib.sha256(data).hexdigest() for name, data in assets.items()}))
