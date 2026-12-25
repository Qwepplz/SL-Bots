import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath, PureWindowsPath

from ..demo_pipeline import demo_match_group, discover_demo_headers, revoked_demo
from .contract import digest, local, read, save
from .map_index import sha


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


def match_keys(m):
    return {("hash", m.match_sha), ("folder", m.source_demo_folder), ("game", m.match_group)}


def read_split(run):
    split = read(run / "inputs/split.json")
    parts = [split[name] for name in ("train", "validation", "test")]
    if digest(parts) != split["sha"]:
        raise ValueError("split identity mismatch")
    for part in parts:
        for row in part:
            if revoked_demo(row["match_sha"], row["match_group"]):
                raise ValueError(f"revoked demo: {row['match_sha']}")
    for field in ("match_group", "match_sha"):
        ids = [row[field] for part in parts for row in part]
        if len(set(ids)) != len(ids):
            raise ValueError("overlapping split")
    return split


def archived_demo(root, archive, member, expected, output=None):
    path = (root / archive).resolve()
    entry = PurePosixPath(member)
    if (not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() != ".rar"
            or entry.is_absolute() or entry.suffix.lower() != ".dem" or ".." in entry.parts
            or any(c in member for c in "*?:\\") or member.startswith(("-", "@"))):
        raise ValueError(f"invalid archive or member: {member}")
    exe = shutil.which("unrar") or local("C:/Program Files/WinRAR/UnRAR.exe")
    windows = str(exe).lower().endswith(".exe")
    filename = str(path)
    if windows and os.name != "nt":
        filename = subprocess.check_output(["wslpath", "-w", path], text=True).strip()
    name = str(PureWindowsPath(entry)) if windows else str(entry)
    digest = hashlib.sha256()
    with subprocess.Popen([exe, "p", "-inul", "-p-", filename, name], stdout=subprocess.PIPE) as proc:
        for chunk in iter(lambda: proc.stdout.read(1024 * 1024), b""):
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
        if proc.wait() or digest.hexdigest() != expected:
            raise ValueError(f"archived demo missing or changed: {member}")


def verified_split(run, baseline=None):
    if baseline is None:
        baseline = read(run / "inputs/baseline.json")
    if baseline["run_id"] != run.name or baseline["purpose"] != "test_only":
        raise ValueError("run identity mismatch or invalidated run")
    split = read_split(run)
    root = local(baseline["demo_root"]).resolve()
    for name in ("train", "validation", "test"):
        for row in split[name]:
            archive = baseline.get("source_archives", {}).get(row["match_sha"])
            if archive:
                archived_demo(root, archive, row["path"], row["match_sha"])
                continue
            path = (root / row["path"]).resolve()
            if (not path.is_relative_to(root) or path.suffix.lower() != ".dem"
                    or not path.is_file() or sha(path) != row["match_sha"]):
                raise ValueError(f"{name} demo missing or changed: {row['path']}")
    return split


def make_split(matches, previous=None):
    groups, exclusions = [], []
    for m in sorted(matches):
        if not re.fullmatch("[0-9a-f]{64}", m.match_sha):
            raise ValueError("full sha256 required")
        if revoked_demo(m.match_sha, m.match_group):
            exclusions.append((m, "revoked"))
            continue
        if m.map_name != "de_mirage" or m.ticks <= 0 or m.duration <= 0:
            exclusions.append((m, "map_or_timebase"))
            continue
        keys = match_keys(m)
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
                for key in match_keys(m):
                    if pinned.setdefault(key, partition) != partition:
                        raise ValueError("previous split overlaps")
    partitions = {"train": [], "validation": [], "test": []}
    pending = []
    for keys, members in sorted(groups, key=lambda pair: min(pair[1])):
        assigned = {pinned[key] for key in keys if key in pinned}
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


def generate(run, baseline, previous_run=None):
    root = local(baseline["demo_root"]).resolve()
    matches = []
    for entry in discover_demo_headers(root):
        header = entry.header
        path = entry.path.relative_to(root)
        group = demo_match_group(header)
        matches.append(MatchRef(entry.sha256, path.parent.as_posix(), group, header.map_name,
                                path.as_posix(), header.playback_ticks, header.playback_time_s))
    prior = None
    if previous_run:
        old = read_split(previous_run)
        parts = [old[name] for name in ("train", "validation", "test")]
        prior = SplitManifest(*(tuple(MatchRef(**r) for r in p) for p in parts), (), old["sha"])
        archived = baseline.get("source_archives", {})
        seen = {m.match_sha for m in matches}
        for part in parts:
            for row in part:
                key = row["match_sha"]
                if key in archived and key not in seen:
                    archived_demo(root, archived[key], row["path"], key)
                    matches.append(MatchRef(**row))
    split = make_split(matches, prior)
    save(run / "inputs/split.json", asdict(split))
    for name in ("train", "validation", "test"):
        print(name, [(m.match_sha[:8], m.source_demo_folder) for m in getattr(split, name)])
    print("excluded", len(split.exclusions), "digest", split.sha)
