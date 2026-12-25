import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.ipc as ipc

from ..demo_pipeline import demo_match_group, read_demo_header, revoked_demo
from .contract import local, read, save
from .manifest import archived_demo, verified_split
from .map_index import sha


def native_frames(rows):
    last = -1
    for row in rows:
        now = row["demo_time_s"]
        if now < last:
            raise ValueError("time reversal")
        yield row["server_tick"], now
        last = now


def event_report(key, arrow, events):
    counts, unknown = Counter(), Counter()
    with events.open(encoding="utf8") as stream:
        for seq, line in enumerate(stream, 1):
            row = json.loads(line)
            if row["match_sha"] != key or row["event_seq"] != seq:
                raise ValueError("source or order mismatch")
            counts[row["kind"]] += 1
            if not row["confidence"]:
                unknown[row["kind"]] += 1
    if not counts["round_end"]:
        raise ValueError("no completed round")
    reader = ipc.open_file(str(arrow))
    frames = sum(1 for _ in native_frames(row for i in range(reader.num_record_batches)
                 for row in reader.get_batch(i).select([0, 1]).to_pylist()))
    if not frames:
        raise ValueError("empty tick data")
    return dict(frames=frames, counts=counts, unknown=unknown)


def cache_dir(run, key, *, replay=False):
    root = run.parent.parent if run.parent.name == "runs" else run.parent
    return root / "cache" / ("replays" if replay else "pro") / key


def extractor(run, baseline):
    if baseline.get("extractor_path"):
        path = baseline["extractor_path"]
        return local(path), baseline["source_hashes"][path]
    path = run / "inputs" / ("demoextract.exe" if os.name == "nt" else "demoextract")
    return path, sha(path)


def cached_events(run, baseline, key, *, replay=False):
    if not replay and baseline.get("events_root"):
        root = local(baseline["events_root"])
        return root / (key + ".arrow"), root / (key + ".jsonl")
    folder = cache_dir(run, key, replay=replay)
    arrow, events = folder / "ticks.arrow", folder / "events.jsonl"
    record = read(folder / "source.json")
    if (record["match_sha"] != key or record["extractor_sha256"] != extractor(run, baseline)[1]
            or record["events"] != sha(events) or record["arrow"] != sha(arrow)):
        raise ValueError(f"cache mismatch: {key}")
    return arrow, events


def replay_identity(replay):
    key = sha(replay)
    header = read_demo_header(replay)
    if header.map_name != "de_mirage" or revoked_demo(key, demo_match_group(header)):
        raise ValueError("invalid or revoked replay")
    return key


def extract_match(run, baseline, match, *, replay=False):
    key = match["match_sha"]
    folder = cache_dir(run, key, replay=replay)
    if folder.exists() or (not replay and baseline.get("events_root")):
        return event_report(key, *cached_events(run, baseline, key, replay=replay))
    source = run.parent.parent if replay else local(baseline["demo_root"])
    binary, expected = extractor(run, baseline)
    if sha(binary) != expected:
        raise ValueError("extractor mismatch")
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        staged = Path(temp) / key
        staged.mkdir()
        arrow, events = staged / "ticks.arrow", staged / "events.jsonl"
        paths = [source / match["path"], arrow, events]
        archive = None if replay else baseline.get("source_archives", {}).get(key)
        if archive:
            paths[0] = Path(temp) / "input.dem"
            with paths[0].open("xb") as output:
                archived_demo(source.resolve(), archive, match["path"], key, output)
        if os.name != "nt" and binary.suffix.lower() == ".exe":
            paths = [subprocess.check_output(["wslpath", "-w", p], text=True).strip() for p in paths]
        subprocess.run([binary, "-input", paths[0], "-output", paths[1], "-purpose", "test_only",
                        "-mirage-events", paths[2]], check=True)
        report = event_report(key, arrow, events)
        save(staged / "source.json", dict(match_sha=key, path=match["path"], extractor_sha256=expected,
                                         arrow=sha(arrow), events=sha(events)))
        staged.rename(folder)
    return report


def extract(run, baseline, replay=None):
    if replay is not None:
        path = replay.resolve()
        if not path.is_relative_to((run / "checks").resolve()) or path.suffix.lower() != ".dem":
            raise ValueError("expected a replay in this run's checks directory")
        key = replay_identity(path)
        match = dict(match_sha=key, path=path.relative_to(run.parent.parent).as_posix())
        print("replay", key[:8], extract_match(run, baseline, match, replay=True), flush=True)
        return
    splits = verified_split(run, baseline)
    for name in ("train", "validation", "test"):
        for match in splits[name]:
            key = match["match_sha"]
            report = extract_match(run, baseline, match)
            path = run / "checks" / (key + ".json")
            if path.exists() and "rounds" in read(path):
                proof = read(cache_dir(run, key) / "source.json")
                report = dict(match=key, rounds=report["counts"]["round_end"],
                              events=proof["events"], arrow=proof["arrow"])
            save(path, report)
            print(name, key[:8], report, flush=True)
