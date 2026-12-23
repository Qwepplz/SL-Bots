import json
import os
import subprocess
from collections import Counter

import pyarrow.ipc as ipc

from .contract import local, read, save


def native_frames(rows):
    last = -1
    for row in rows:
        now = row["demo_time_s"]
        if now < last:
            raise ValueError("time reversal")
        yield row["server_tick"], now
        last = now


def extract(run, baseline):
    binary = run / "inputs" / ("demoextract.exe" if os.name == "nt" else "demoextract")
    reused = baseline.get("events_root")
    root = local(reused) if reused else run / "derived/events"
    if not reused:
        root.mkdir(exist_ok=True, parents=True)
    splits = read(run / "inputs/split.json")
    for name in ("train", "validation", "test"):
        for match in splits[name]:
            sha = match["match_sha"]
            arrow, events = root / (sha + ".arrow"), root / (sha + ".jsonl")
            if not reused and not events.exists() and not arrow.exists():
                subprocess.run([binary, "-input", local(baseline["demo_root"]) / match["path"],
                                "-output", arrow, "-purpose", "test_only",
                                "-mirage-events", events], check=True)
            counts, unknown = Counter(), Counter()
            with events.open(encoding="utf8") as stream:
                for seq, line in enumerate(stream, 1):
                    row = json.loads(line)
                    if row["match_sha"] != sha or row["event_seq"] != seq:
                        raise ValueError("source or order mismatch")
                    counts[row["kind"]] += 1
                    if not row["confidence"]:
                        unknown[row["kind"]] += 1
            if not counts["round_end"]:
                raise ValueError("no completed round")
            reader = ipc.open_file(str(arrow))
            frames = sum(1 for _ in native_frames(row for i in range(reader.num_record_batches)
                         for row in reader.get_batch(i).select([0, 1]).to_pylist()))
            report = dict(frames=frames, counts=counts, unknown=unknown)
            save(run / "checks" / (sha + ".json"), report)
            print(name, sha[:8], report, flush=True)
