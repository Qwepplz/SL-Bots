import re
from dataclasses import asdict, dataclass

from ..demo_pipeline import discover_demo_headers
from .contract import digest, local, save


@dataclass(frozen=True, order=True)
class MatchRef:
    match_sha: str
    source_demo_folder: str
    match_group: str
    map_name: str
    path: str
    ticks: int
    duration: float


@dataclass(frozen=True)
class SplitManifest:
    train: tuple
    validation: tuple
    test: tuple
    exclusions: tuple
    sha: str


def make_split(matches, previous=None):
    groups, exclusions = [], []
    for m in sorted(matches):
        if not re.fullmatch("[0-9a-f]{64}", m.match_sha):
            raise ValueError("full sha256 required")
        if m.map_name != "de_mirage" or m.ticks <= 0 or m.duration <= 0:
            exclusions.append((m, "map_or_timebase"))
            continue
        keys = {("hash", m.match_sha), ("folder", m.source_demo_folder), ("game", m.match_group)}
        members = [m]
        for known, rows in groups.copy():
            if known & keys:
                groups.remove((known, rows))
                keys.update(known)
                members.extend(rows)
        groups.append((keys, members))
    pinned = {}
    if previous:
        for partition in ("train", "validation", "test"):
            for m in getattr(previous, partition):
                pinned[m.match_sha] = partition
    partitions = {"train": [], "validation": [], "test": []}
    pending = []
    for _, members in sorted(groups, key=lambda pair: min(pair[1])):
        assigned = {pinned[m.match_sha] for m in members if m.match_sha in pinned}
        if len(assigned) > 1:
            raise ValueError("previous split overlaps")
        first, *duplicates = sorted(members)
        exclusions.extend((m, "same_source") for m in duplicates)
        if assigned:
            partitions[assigned.pop()].append(first)
        else:
            pending.append(first)
    if len(groups) >= 3:
        for name in ("test", "validation"):
            while pending and len(partitions[name]) < max(1, len(groups) // 10):
                partitions[name].append(pending.pop())
    partitions["train"].extend(pending)
    values = [tuple(sorted(v)) for v in partitions.values()]
    return SplitManifest(*values, tuple(exclusions), digest([[asdict(m) for m in v] for v in values]))


def generate(run, baseline):
    root = local(baseline["demo_root"]).resolve()
    matches = []
    for entry in discover_demo_headers(root):
        header = entry.header
        path = entry.path.relative_to(root)
        group = digest([header.server_name, header.map_name, header.playback_ticks,
                        header.playback_frames, header.playback_time_s])
        matches.append(MatchRef(entry.sha256, path.parent.as_posix(), group, header.map_name,
                                path.as_posix(), header.playback_ticks, header.playback_time_s))
    split = make_split(matches)
    save(run / "inputs/split.json", asdict(split))
    for name in ("train", "validation", "test"):
        print(name, [(m.match_sha[:8], m.source_demo_folder) for m in getattr(split, name)])
    print("excluded", len(split.exclusions), "digest", split.sha)
