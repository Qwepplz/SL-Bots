"""Static, directed navigation and feedback for goal control."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
from .goal_contracts import TaskFeedbackV4, TaskKindV4, TaskStatusV4

Vec3 = tuple[float, float, float]

def _vec(value) -> Vec3:
    result = tuple(float(x) for x in value)
    if len(result) != 3 or not all(math.isfinite(x) for x in result):
        raise ValueError("finite xyz required")
    return result

@dataclass(frozen=True)
class NavAreaV4:
    id: int
    center: Vec3
    place: str
    flags: int
    standable: bool = True

@dataclass(frozen=True)
class NavEdgeV4:
    source: int
    target: int
    portal: Vec3
    half_width: float
    kind: str
    verified: bool
    time_cost: float

    @property
    def supported(self):
        return self.verified and self.kind in {"walk", "crouch", "drop", "jump", "ladder"}

@dataclass(frozen=True)
class AnchorV4:
    key: str
    area_id: int
    position: Vec3
    place: str

@dataclass(frozen=True)
class NavGraphV4:
    map_name: str
    sha256: str
    bsp_sha256: str
    nav_sha256: str
    areas: dict[int, NavAreaV4]
    edges: tuple[NavEdgeV4, ...]
    anchors: dict[str, AnchorV4]

@dataclass
class RoutePlanV4:
    route_id: int
    goal_key: str
    goal_area: int
    goal_position: Vec3
    area_ids: tuple[int, ...] = ()
    navigation_points: tuple[Vec3, ...] = ()
    waypoints: tuple[Vec3, ...] = ()
    waypoint_offset: int = 0
    constraints: tuple[str, ...] = ()
    portal_widths: tuple[float, ...] = ()
    estimated_time_s: float = 0.0
    status: str = "running"
    reason: str = ""
    history: deque = field(default_factory=deque, repr=False)
    replans: deque = field(default_factory=deque, repr=False)
    recovery_until: int | None = None
    failed: bool = False
    last_tick: int = -1
    last_feedback: TaskFeedbackV4 | None = None

def load_nav_graph(path: Path, expected_hash: str) -> NavGraphV4:
    return _decode_nav_graph(Path(path).read_bytes(), expected_hash)

def _decode_nav_graph(blob: bytes, expected_hash: str) -> NavGraphV4:
    digest = hashlib.sha256(blob).hexdigest()
    if digest != expected_hash:
        raise ValueError("navigation graph hash mismatch")
    raw = json.loads(blob)
    if raw.get("schema") != "nav-graph-v4" or raw.get("map") != "de_mirage":
        raise ValueError("nav-graph-v4 de_mirage required")
    for name in ("bsp_sha256", "nav_sha256"):
        value = raw.get(name, "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"invalid {name}")
    areas = {}
    for a in raw["areas"]:
        ident = a["id"]
        if not isinstance(ident, int) or ident <= 0 or ident in areas:
            raise ValueError("unique positive area ids required")
        standable=a.get("center_standable",True)
        if type(standable) is not bool: raise ValueError("standable must be boolean")
        if "bounds_min" in a: _vec(a["bounds_min"]); _vec(a["bounds_max"])
        areas[ident] = NavAreaV4(ident, _vec(a["center"]), str(a.get("place", "")), int(a["flags"]),standable)
    if not areas:
        raise ValueError("empty navigation graph")
    edges, pairs = [], set()
    for e in raw["edges"]:
        source, target = e["from"], e["to"]
        if source not in areas or target not in areas or (source, target) in pairs:
            raise ValueError("invalid or duplicate directed edge")
        pairs.add((source, target))
        width = float(e["half_width"])
        kind = str(e["kind"])
        speed = 100.0 if kind == "crouch" else 250.0
        cost = float(e.get("time_cost", max(math.dist(areas[source].center, areas[target].center) / speed, 1 / 128)))
        if not math.isfinite(width) or width < 0 or not math.isfinite(cost) or cost <= 0:
            raise ValueError("invalid edge geometry/time")
        if not isinstance(e["verified"], bool):
            raise ValueError("edge verified must be boolean")
        edges.append(NavEdgeV4(source, target, _vec(e["portal"]), width, kind, e["verified"], cost))
    prefix = f"{raw['map']}:{digest}:area:"
    anchors = {prefix + str(i): AnchorV4(prefix + str(i), i, a.center, a.place)
               for i, a in sorted(areas.items())}
    return NavGraphV4(raw["map"], digest, raw["bsp_sha256"], raw["nav_sha256"],
                      areas, tuple(sorted(edges, key=lambda e:(e.source,e.target))), anchors)

def _search(graph, start, goal, blocked_edges, supported=True):
    # A* with an admissible zero heuristic also handles directed drop/ladder time costs.
    adjacent = {}
    for edge in graph.edges:
        if (edge.source, edge.target) not in blocked_edges and (not supported or edge.supported):
            adjacent.setdefault(edge.source, []).append(edge)
    queue, cost, parent = [(0.0, start)], {start: 0.0}, {}
    while queue:
        current_cost, area = heapq.heappop(queue)
        if current_cost != cost[area]: continue
        if area == goal:
            path = []
            while area != start:
                edge = parent[area]; path.append(edge); area = edge.source
            return tuple(reversed(path))
        for edge in adjacent.get(area, ()):
            candidate = current_cost + edge.time_cost
            if candidate < cost.get(edge.target, math.inf):
                cost[edge.target] = candidate; parent[edge.target] = edge
                heapq.heappush(queue, (candidate, edge.target))
    return None

def plan_route(graph: NavGraphV4, start_area: int, goal_key: str,
               via_anchor_key: str | None, blocked_edges: frozenset[tuple[int,int]]) -> RoutePlanV4:
    goal = graph.anchors.get(goal_key)
    route_id = int.from_bytes(hashlib.sha256(json.dumps(
        [graph.sha256, start_area, goal_key, via_anchor_key, sorted(blocked_edges)]).encode()).digest()[:4], "little")
    if (goal is None or not graph.areas[goal.area_id].standable or
        (via_anchor_key is not None and (via_anchor_key not in graph.anchors or
         not graph.areas[graph.anchors[via_anchor_key].area_id].standable))):
        return RoutePlanV4(route_id, goal_key, -1, (0,0,0), status="invalid_goal")
    result = RoutePlanV4(route_id, goal_key, goal.area_id, goal.position)
    if start_area not in graph.areas:
        result.status = "unreachable"; return result
    destinations = [graph.anchors[via_anchor_key].area_id, goal.area_id] if via_anchor_key else [goal.area_id]
    selected, current = [], start_area
    for destination in destinations:
        segment = _search(graph, current, destination, blocked_edges)
        if segment is None:
            raw = _search(graph, current, destination, blocked_edges, supported=False)
            result.status = "unsupported" if raw is not None else "unreachable"
            return result
        selected.extend(segment); current = destination
    result.area_ids = (start_area,) + tuple(edge.target for edge in selected)
    result.navigation_points = tuple(edge.portal for edge in selected) + (goal.position,)
    result.waypoints = result.navigation_points[:3]
    result.constraints = tuple(edge.kind for edge in selected)
    result.portal_widths = tuple(edge.half_width for edge in selected)
    result.estimated_time_s = sum(edge.time_cost for edge in selected)
    return result

def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)

def update_route_feedback(route: RoutePlanV4, position: Vec3, tick: int, task) -> TaskFeedbackV4:
    pos = _vec(position); task_id = int(_field(task, "task_id", 0))
    if tick < route.last_tick:
        raise ValueError("route ticks must be monotonic")
    if tick == route.last_tick and route.last_feedback is not None:
        return route.last_feedback
    route.last_tick = tick
    kind = _field(task, "kind", _field(task, "task_kind", TaskKindV4.MOVE))
    nav = _field(task, "nav_area_id")
    required = _field(task, "requires_movement", kind != TaskKindV4.HOLD)
    if route.status != "running" or route.failed:
        fb = TaskFeedbackV4(task_id, TaskStatusV4.FAILED, route.reason or route.status)
    else:
        index = max((i for i,a in enumerate(route.area_ids) if a == nav), default=0)
        points = route.navigation_points[index:]
        route.waypoint_offset = index
        route.waypoints = points[:3]
        remaining = math.dist(pos, points[0]) if points else 0.0
        remaining += sum(math.dist(a,b) for a,b in zip(points, points[1:]))
        xy = math.hypot(pos[0]-route.goal_position[0], pos[1]-route.goal_position[1])
        arrived = nav == route.goal_area and xy <= (96 if kind == TaskKindV4.FOLLOW else 32) and abs(pos[2]-route.goal_position[2]) <= 18
        reason, status, blocked = "", TaskStatusV4.RUNNING, 0.0
        if arrived:
            status = TaskStatusV4.ARRIVED; route.history.clear(); route.recovery_until = None
        elif not required:
            route.history.clear(); route.recovery_until = None
        elif route.recovery_until is not None:
            status = TaskStatusV4.BLOCKED
            blocked = max(0, (tick - route.history[0][0])/128) if route.history else 0
            if tick >= route.recovery_until:
                while route.replans and route.replans[0] <= tick-640: route.replans.popleft()
                route.recovery_until = None
                route.history.clear(); route.history.append((tick, pos, remaining))
                if len(route.replans) >= 2:
                    status = TaskStatusV4.FAILED; reason = "replan_limit"; route.failed = True
                else:
                    route.replans.append(tick); reason = "replan"
        else:
            route.history.append((tick,pos,remaining))
            while len(route.history)>1 and route.history[1][0] <= tick-128: route.history.popleft()
            previous_tick, previous_pos, previous_remaining = route.history[0]
            if tick-previous_tick >= 128 and previous_remaining-remaining < 8 and math.dist(pos,previous_pos) < 8:
                status = TaskStatusV4.BLOCKED; reason = "no_progress"; blocked = (tick-previous_tick)/128
                route.recovery_until = tick+64
        fb = TaskFeedbackV4(task_id, status, reason, remaining, blocked)
    route.last_feedback = fb
    return fb


@dataclass(frozen=True)
class AnchorCatalogV4:
    graph: NavGraphV4
    sha256: str
    regions: dict[str, tuple[str, ...]]
    coverage: dict

@dataclass(frozen=True)
class GoalCandidateV4:
    key: str
    area_id: int
    position: Vec3
    level: int
    members: tuple[str, ...] = ()
    task_kind: TaskKindV4 = TaskKindV4.MOVE
    available: bool = True

def build_anchor_catalog(graph: NavGraphV4) -> AnchorCatalogV4:
    adjacent = {}
    for edge in graph.edges:
        adjacent.setdefault(edge.source, set()).add(edge.target)
        adjacent.setdefault(edge.target, set()).add(edge.source)
    area_keys = {a.area_id:k for k,a in graph.anchors.items()}
    unseen, ordered = set(graph.areas), []
    while unseen:
        root = min(unseen, key=lambda i:(graph.areas[i].place, i))
        queue = deque([root]); unseen.remove(root)
        while queue:
            current = queue.popleft(); ordered.append(area_keys[current])
            neighbors = sorted(adjacent.get(current, ()), key=lambda i:(graph.areas[i].place, i))
            for neighbor in neighbors:
                if neighbor in unseen:
                    unseen.remove(neighbor); queue.append(neighbor)
    # One local slot is reserved for the executing goal from another region.
    if len(ordered) > 64 * 63:
        raise ValueError("two candidate levels cannot cover this catalog without dropping anchors")
    regions = {f"{graph.map_name}:{graph.sha256}:region:{i//63:03d}": tuple(ordered[i:i+63])
               for i in range(0,len(ordered),63)}
    coverage = {"total_anchors":len(ordered), "covered_anchors":len(set(ordered)),
                "discarded_anchors":0, "max_local":max(map(len,regions.values())),
                "grouping":"static_place_connected_bfs_63", "region_count":len(regions)}
    digest = hashlib.sha256(json.dumps([graph.sha256,regions,coverage],sort_keys=True).encode()).hexdigest()
    return AnchorCatalogV4(graph,digest,regions,coverage)

def _catalog_dict(catalog: AnchorCatalogV4):
    return {"schema":"anchor-catalog-v4", "map":catalog.graph.map_name,
            "graph_sha256":catalog.graph.sha256, "catalog_sha256":catalog.sha256,
            "regions":catalog.regions, "coverage":catalog.coverage,
            "anchors":{k:{"area_id":a.area_id,"position":a.position,"place":a.place}
                       for k,a in catalog.graph.anchors.items()}}

def export_nav_cli(args, cfg):
    source = getattr(args,"input",None)
    if source is None:
        raise ValueError("--input requires a real NavMesh provider export")
    raw = json.loads(source.read_bytes())
    if raw.get("schema") == "nav-provider-export-v4":
        if getattr(args,"bsp",None) is None or getattr(args,"nav",None) is None:
            raise ValueError("--bsp and --nav are required to bind the provider export")
        if raw.get("map") != "de_mirage" or raw.get("provider_magic") != 0xFEEDFACE:
            raise ValueError("invalid provider/map")
        raw["schema"] = "nav-graph-v4"
        raw["bsp_sha256"] = hashlib.sha256(args.bsp.read_bytes()).hexdigest()
        raw["nav_sha256"] = hashlib.sha256(args.nav.read_bytes()).hexdigest()
    elif raw.get("schema") != "nav-graph-v4":
        raise ValueError("nav provider export or nav-graph-v4 required")
    output = args.output or cfg.data_root / "nav" / "de_mirage.graph.json"
    raw["areas"] = sorted(raw["areas"], key=lambda a:a["id"])
    raw["edges"] = sorted(raw["edges"], key=lambda e:(e["from"],e["to"]))
    blob = json.dumps(raw,sort_keys=True,separators=(",",":")).encode()
    graph = _decode_nav_graph(blob,hashlib.sha256(blob).hexdigest())
    catalog = build_anchor_catalog(graph)
    if args.dry_run:
        print(json.dumps({"status":"validated_source_only","map":raw.get("map"),"areas":len(raw.get("areas",[]))}))
        return 0
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_bytes(blob)
    output.with_name("de_mirage.anchors.json").write_text(json.dumps(_catalog_dict(catalog),sort_keys=True),encoding="utf-8")
    print(json.dumps({"graph":str(output),"sha256":graph.sha256,"coverage":catalog.coverage},sort_keys=True))
    return 0


def build_goal_candidates(observation, context, task, catalogs) -> tuple[GoalCandidateV4, ...]:
    catalog = catalogs["anchors"] if isinstance(catalogs, dict) else catalogs
    if not isinstance(catalog, AnchorCatalogV4):
        raise ValueError("hash-bound AnchorCatalogV4 required")
    graph = catalog.graph
    start = _field(context,"nav_area_id")
    blocked = frozenset(_field(context,"blocked_edges",()))
    reachable, queue = {start}, deque([start])
    adjacent = {}
    for edge in graph.edges:
        if edge.supported and (edge.source,edge.target) not in blocked:
            adjacent.setdefault(edge.source,[]).append(edge.target)
    while queue:
        for target in adjacent.get(queue.popleft(),()):
            if target not in reachable:
                reachable.add(target); queue.append(target)
    current = _field(task,"goal_key")
    current_region = next((region for region,members in catalog.regions.items() if current in members),None)
    region = _field(context,"region_key")
    result = []
    if region is None:
        for key,members in catalog.regions.items():
            selected = tuple(k for k in members if graph.anchors[k].area_id in reachable and graph.areas[graph.anchors[k].area_id].standable)
            if not selected and key != current_region: continue
            if not selected: selected = (current,)
            position = tuple(sum(graph.anchors[k].position[j] for k in selected)/len(selected) for j in range(3))
            result.append(GoalCandidateV4(key,-1,position,0,selected,available=any(graph.areas[graph.anchors[k].area_id].standable and graph.anchors[k].area_id in reachable for k in selected)))
    else:
        if region not in catalog.regions:
            raise ValueError("region key/catalog mismatch")
        selected = [k for k in catalog.regions[region] if graph.anchors[k].area_id in reachable and graph.areas[graph.anchors[k].area_id].standable]
        if current in graph.anchors and current not in selected: selected.append(current)
        for key in selected:
            anchor=graph.anchors[key]
            result.append(GoalCandidateV4(key,anchor.area_id,anchor.position,1,
                                         available=anchor.area_id in reachable and graph.areas[anchor.area_id].standable))
    if len(result)>64:
        raise ValueError("candidate coverage exceeds the frozen two-level capacity")
    return tuple(result)

