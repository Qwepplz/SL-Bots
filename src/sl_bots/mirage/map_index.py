import hashlib
import heapq
import math
import re
import struct
from collections import defaultdict

import yaml

from .contract import CONFIG, local, read


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def distances(edges, start):
    result = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != result[node]:
            continue
        for other, delta in edges.get(node, ()):
            if delta <= 0 or not math.isfinite(delta):
                raise ValueError("invalid movement time")
            if cost + delta < result.get(other, math.inf):
                result[other] = cost + delta
                heapq.heappush(queue, (cost + delta, other))
    return result


def nearest(points, pos):
    return min(points, key=lambda i: (math.dist(points[i], pos), i))


def apply_nav_places(areas, raw):
    offset = 0

    def take(fmt):
        nonlocal offset
        record = struct.Struct("<" + fmt)
        if offset + record.size > len(raw):
            raise ValueError("truncated NAV")
        values = record.unpack_from(raw, offset)
        offset += record.size
        return values[0] if len(values) == 1 else values

    if take("III") != (0xFEEDFACE, 16, 1):
        raise ValueError("unsupported Mirage NAV version")
    take("IB")
    names = [""]
    for _ in range(take("H")):
        names.append(take(f"{take('H')}s").rstrip(b"\0").decode())
    take("B")
    pending = {a["id"]: a for a in areas}
    if take("I") != len(areas) or len(pending) != len(areas):
        raise ValueError("NAV area count mismatch")
    for _ in areas:
        aid, _, x, y, _, u, v, *_ = take("II8f")
        area = pending.pop(aid, None)
        if area is None or math.dist(area["center"][:2], ((x+u)/2, (y+v)/2)) > 0.001:
            raise ValueError("NAV area mismatch")
        for _ in range(4):
            count = take("I")
            offset += count * 4
        spots = take("B")
        offset += spots * 17
        for _ in range(take("I")):
            offset += 10
            encounters = take("B")
            offset += encounters * 5
        place = take("H")
        if place >= len(names):
            raise ValueError("invalid NAV place")
        area["place"] = names[place]
        for _ in range(2):
            ladders = take("I")
            offset += ladders * 4
        offset += 24
        visible = take("I")
        offset += visible * 5 + 4
        hiding = take("B")
        offset += hiding * 14
        if offset > len(raw):
            raise ValueError("truncated NAV area")


def bomb_sites(bsp):
    with bsp.open("rb") as f:
        if f.read(8) != b"VBSP\x15\0\0\0":
            raise ValueError("unsupported Mirage BSP")

        def lump(index):
            f.seek(8 + 16*index)
            offset, size = struct.unpack("<II", f.read(8))
            f.seek(offset)
            return f.read(size)

        entities, models = lump(0), lump(14)
    sites = {}
    for entry in re.findall(rb'\{[^{}]*"func_bomb_target"[^{}]*\}', entities):
        fields = dict(re.findall(rb'"([^"]+)"\s*"([^"]*)"', entry))
        site = fields[b"targetname"].decode().removesuffix(" site")
        model = int(fields[b"model"].removeprefix(b"*"))
        sites[site] = struct.unpack_from("<6f", models, model*48)
    if set(sites) != {"A", "B"}:
        raise ValueError("missing Mirage plant volumes")
    return sites


def build_map(nav, bsp, zones, *, sites=None):
    if nav["schema"] != "nav-graph-v4" or nav["map"] != "de_mirage":
        raise ValueError("wrong map")
    if bsp and sha(bsp) != nav["bsp_sha256"]:
        raise ValueError("BSP mismatch")
    if bsp:
        sites = bomb_sites(bsp)
    areas = {a["id"]: a for a in nav["areas"]}
    points = {i: a["center"] for i, a in areas.items()}
    reverse = defaultdict(list)
    for edge in nav["edges"]:
        if not edge["verified"]:
            continue
        src, dst = edge["from"], edge["to"]
        speed = 100 if edge["kind"] == "crouch" else 250
        reverse[dst].append((src, max(1/128, math.dist(points[src], points[dst]) / speed)))
    anchors, eta = {}, {}
    for name, places in zones.items():
        candidates = {i: points[i] for i, a in areas.items() if a["place"] in places
                      and a.get("center_standable", True) and i in reverse}
        if sites and name in sites:
            x, y, z, u, v, w = sites[name]
            candidates = {i: p for i, p in candidates.items()
                          if x+16 <= p[0] <= u-16 and y+16 <= p[1] <= v-16 and z-18 <= p[2] <= w}
            center = [(x+u)/2, (y+v)/2, z]
        elif candidates:
            center = [sum(axis)/len(candidates) for axis in zip(*candidates.values())]
        if not candidates:
            raise ValueError(name)
        anchor = nearest(candidates, center)
        anchors[name] = anchor
        eta[name] = distances(reverse, anchor)
    return dict(bsp_sha256=nav["bsp_sha256"], nav_sha256=nav["nav_sha256"],
                verified=bool(bsp), anchors=anchors, eta=eta, points=points, zones=zones)


def load_map(baseline):
    graph = local(baseline["graph_path"])
    if sha(graph) != baseline["source_hashes"][baseline["graph_path"]]:
        raise ValueError("graph drift")
    nav = read(graph)
    raw = local(baseline["nav_path"]).read_bytes()
    if nav["nav_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("NAV mismatch")
    apply_nav_places(nav["areas"], raw)
    zones = yaml.safe_load((CONFIG / "zones.yaml").read_text(encoding="utf8"))
    return build_map(nav, local(baseline["bsp_path"]) if baseline["bsp_path"] else None, zones)
