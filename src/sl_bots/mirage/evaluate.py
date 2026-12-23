from collections import Counter, defaultdict

import numpy as np

from .contract import digest, read, save
from .map_index import sha


def load_frozen(run):
    import torch
    from .model import Ranker
    from .train import checked_partitions
    from .observations import SCHEMA

    frozen = read(run / "models/frozen.json")
    stats = read(run / "derived/stats.json")
    checked_partitions(run, stats["split"])
    path = run / "models" / ("seed-%d/best.pt" % frozen["seed"])
    if (sha(path) != frozen["model"] or digest(stats) != frozen["identity"]["stats"]
            or stats["features"] != SCHEMA.sha or not stats["map_verified"]):
        raise ValueError("frozen identity mismatch")
    for name, expected in frozen["identity"]["assets"].items():
        if sha(run / "derived" / name) != expected:
            raise ValueError("asset drift")
    model = Ranker()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), stats, frozen


def ranking(scores, legal, keys):
    indices = [i for i, ok in enumerate(legal) if ok]
    result = []
    while indices:
        best = max(scores[i] for i in indices)
        tied = [i for i in indices if best - scores[i] <= 1e-4]
        if not tied:
            raise ValueError("non-finite score")
        result.extend(sorted(tied, key=lambda i: keys[i]))
        indices = [i for i in indices if i not in tied]
    return result


def metrics(scores, row):
    legal = np.asarray(row["legal"])
    pos = np.asarray(row["positive"]) & legal
    order = ranking(scores, legal, row["keys"])
    nll = np.logaddexp.reduce(scores[legal]) - np.logaddexp.reduce(scores[pos])
    return [float(pos[order[0]]), float(pos[order[:3]].any()), float(nll)]


def coverage_summary(coverage):
    counts = Counter()
    for match in coverage.values():
        counts.update(match)

    def total(reason):
        return counts["personal/" + reason] + counts["team/" + reason]

    retained = sum(total(reason) for reason in ("movement", "effect", "declined"))
    interpretable = retained + total("unmatched_throw") + total("uncovered_or_pruned")
    pruned = counts["pruned_candidates"]
    return dict(interpretable=interpretable, truncated=total("truncated"),
                retained=retained, pruned=pruned, masked=counts["all_masked"],
                unmatched=total("unmatched_throw"),
                throws={k: counts["throw/" + k] for k in ("smoke", "fire", "flash", "he", "unknown")},
                executable_fraction=retained/interpretable if interpretable and not pruned else None,
                retained_fraction=1.0 if retained and not pruned else None)


def heldout_summary(groups, matches):
    modes = ("team", "personal")
    if not matches or any(not groups.get(f"{match}/{mode}", {}).get("n")
                          for match in matches for mode in modes):
        return dict(verdict="insufficient", equal_weight=None)
    values = np.array([[groups[f"{match}/{mode}"]["model_rule"] for mode in modes]
                       for match in matches])
    per_mode = values.mean(axis=0)
    delta = per_mode[:, 0, 0] - per_mode[:, 1, 0]
    passed = delta.mean() >= .03 and delta.min() >= -.02
    return dict(verdict="pass" if passed else "fail", equal_weight=per_mode.mean(axis=0).tolist(),
                mode_delta=dict(zip(modes, delta.tolist())), top1_delta=float(delta.mean()))


def evaluate(run):
    import torch
    import pyarrow.parquet as pq
    from .train import tensors

    model, stats, frozen = load_frozen(run)
    by = defaultdict(list)
    counts = defaultdict(int)
    matches = read(run / "inputs/split.json")["test"]
    for match in matches:
        path = run / "derived/groups/test" / (match["match_sha"] + ".parquet")
        for batch in pq.ParquetFile(path).iter_batches(256):
            rows = []
            for row in batch.to_pylist():
                if row["match_sha"] != path.stem:
                    raise ValueError("test partition content mismatch")
                key = "/".join((path.stem, row["mode"], str(row["team"]),
                                row["throw"] or "none", row["reason"]))
                counts[key] += 1
                if row["confidence"]:
                    rows.append(row)
            if not rows:
                continue
            with torch.no_grad():
                scores = model(*tensors(rows, stats, "cpu")[:3]).numpy()
            for row, logits in zip(rows, scores):
                c = np.asarray(row["candidates"])
                rule = 3*c[:, 19] + 2*c[:, 28] + c[:, 16] - c[:, 21]/100
                n = len(c)
                pair = [metrics(logits[:n], row), metrics(rule, row)]
                by[path.stem + "/" + row["mode"]].append(pair)
                phase = "planted" if row["state"][5] else (
                    "early" if row["state"][6] else "middle" if row["state"][7] else "late")
                by[f'{path.stem}/{row["mode"]}/{row["team"]}/{phase}/{row["throw"] or "none"}'].append(pair)
    means = {key: dict(n=len(v), model_rule=np.mean(v, axis=0).tolist()) for key, v in by.items()}
    summary = heldout_summary(means, [m["match_sha"] for m in matches])
    save(run / "checks/heldout.json", dict(seed=frozen["seed"], groups=means, counts=dict(counts),
         validation=frozen["validation"], test_matches=len(matches), generalization="insufficient",
         coverage=coverage_summary(read(run / "checks/coverage.json")),
         columns=["top1", "top3", "nll"], purpose="test_only", **summary))
    print(summary)


def summarize_run(ticks, decisions, effects, process_samples):
    rows = {}
    bad = False
    expected = ticks[0]["expected"] if ticks else 0
    for row in ticks:
        key = row.get("round"), row["tick"]
        value = row.get("ms")
        if value is None and row.get("executed") is False:
            value = 0
        if value is None or value < 0 or not np.isfinite(value):
            bad = True
            continue
        if key in rows or row.get("expected") != expected:
            bad = True
        rows[key] = value
    metadata = ticks[0] if ticks else {}
    by_round = defaultdict(list)
    for uid, tick in rows:
        by_round[uid].append(tick)
    gaps = sum(max(seq) - min(seq) + 1 - len(seq) for seq in by_round.values())
    missing = max(expected - len(rows), gaps, 0)
    if len(rows) > expected:
        bad = True
    for stream in (ticks, decisions, effects, process_samples):
        for item in stream:
            if (item.get("package") != metadata.get("package") or item.get("match") != metadata.get("match")
                    or item.get("round") is None or item.get("generation") is None
                    or (item.get("round"), item.get("tick")) not in rows):
                bad = True
    if any("extra_processes" not in p for p in process_samples):
        bad = True
    values = list(rows.values())
    mean = float(np.mean(values)) if values else None
    p99, p999 = np.quantile(values, [0.99, 0.999], method="higher").tolist() if values else (None, None)
    controlled = sum(d["owner"] == "policy" for d in decisions)
    failed = any(d.get("violation") for d in decisions)
    if values and (mean > 0.10 or p99 > 0.50 or p999 > 1.0):
        failed = True
    valid = (not bad and not missing and expected > 0 and process_samples
             and metadata.get("calibrated") and metadata.get("complete")
             and metadata.get("speed") == 1 and metadata.get("tickrate") == 128
             and metadata.get("seats") == [5, 5] and metadata.get("unique_serials") == 10
             and all(metadata.get(k) for k in ("match", "package", "scenario", "side", "baseline")))
    events = {}
    for kind in ("entry", "utility"):
        selected = [e for e in effects if e["kind"] == kind and e.get("eligible")]
        events[kind] = [sum(bool(e["success"]) for e in selected), len(selected)]
    if any(p.get("extra_processes", 0) for p in process_samples):
        failed = True
    return dict(verdict="fail" if failed else "pass" if valid else "insufficient",
                controlled=controlled, observed=len(rows), expected=expected, missing=missing,
                mean=mean, p99=p99, p999=p999, events=events,
                cpu=float(np.mean([p["cpu"] for p in process_samples])) if process_samples else None,
                rss=max((p["rss_mib"] for p in process_samples), default=None),
                identity={k: metadata.get(k) for k in ("match", "package", "scenario", "side", "baseline")})


def compare_runs(pairs, limits):
    insufficient = dict(verdict="insufficient", pairs=len(pairs))
    if not pairs or any(not a or not b for a, b in pairs):
        return insufficient
    if any(r["verdict"] == "fail" for pair in pairs for r in pair):
        return dict(verdict="fail", reason="run_budget_or_violation")
    if any(r["verdict"] != "pass" for pair in pairs for r in pair):
        return insufficient
    if any(a["controlled"] or not b["controlled"] for a, b in pairs):
        return insufficient
    scenarios = defaultdict(set)
    for a, b in pairs:
        left, right = a["identity"], b["identity"]
        if any(left[k] != right[k] for k in ("scenario", "side", "baseline")):
            return insufficient
        if left["side"] in scenarios[left["scenario"]] or left["package"] == right["package"]:
            return insufficient
        scenarios[left["scenario"]].add(left["side"])
        if (b["cpu"] - a["cpu"] > limits.get("cpu", 5)
                or b["rss"] - a["rss"] > limits.get("rss", 32)):
            return dict(verdict="fail", reason="process_budget")
    if (sum(len(s) == 2 for s in scenarios.values()) < 3
            or len({r["identity"]["match"] for pair in pairs for r in pair}) != 2*len(pairs)
            or len({b["identity"]["package"] for _, b in pairs}) != 1):
        return insufficient
    rng = np.random.default_rng(7)
    report = {}
    for kind in ("entry", "utility"):
        counts = np.array([[r["events"][kind] for r in pair] for pair in pairs])
        totals = counts[:, :, 1].sum(axis=0)
        if totals.min() < 30 or counts[:, :, 1].min() == 0:
            return insufficient
        rates = counts[:, :, 0] / counts[:, :, 1]
        delta = rates[:, 1] - rates[:, 0]
        distribution = rng.choice(delta, (10000, len(delta))).mean(axis=1)
        report[kind] = dict(delta=float(delta.mean()), totals=totals.tolist(),
                            ci=np.quantile(distribution, [0.025, 0.975]).tolist())
    a, b = sorted(report.values(), key=lambda x: x["delta"], reverse=True)
    verdict = "pass"
    if a["delta"] < 0.05 or b["delta"] < -0.02:
        verdict = "fail"
    elif a["ci"][0] <= 0 or b["ci"][0] < -0.02:
        verdict = "insufficient"
    return dict(verdict=verdict, pairs=len(pairs), metrics=report)


def compare(run):
    path = run / "checks/pairs.json"
    pairs = []
    for pair in read(path) if path.exists() else []:
        pairs.append([summarize_run(**entry) if entry else None for entry in pair])
    result = compare_runs(pairs, {})
    save(run / "checks/acceptance.json", dict(result, runs=pairs))
    print(result)



def read_trace(path):
    import struct

    payload = path.read_bytes()
    if len(payload) < 16:
        raise ValueError("short trace")
    version, count, dropped, rate = struct.unpack_from("<4i", payload)
    if version != 1 or rate != 128 or count <= 0 or len(payload) != 16 + 56*count or dropped < 0:
        raise ValueError("invalid trace")
    rows = list(struct.iter_unpack("<8i6f", payload[16:]))
    phases = np.asarray([row[8:] for row in rows]) * 1000
    if not np.isfinite(phases).all() or phases.min() < 0:
        raise ValueError("invalid timing")
    gaps = 0
    for a, b in zip(rows, rows[1:]):
        if a[0] == b[0]:
            if b[1] <= a[1]:
                raise ValueError("unordered trace")
            gaps += b[1] - a[1] - 1
    names = ("total", "observe", "candidates", "score", "dispatch", "cleanup")
    p99, p999 = np.quantile(phases[:, 0], [0.99, 0.999], method="higher")
    return dict(observed=count, dropped=dropped, gaps=gaps, mean_ms=dict(zip(names, phases.mean(axis=0))),
                p99_ms=p99, p999_ms=p999, max_ms=phases[:, 0].max(),
                serials=sorted({row[2] for row in rows if row[2]}),
                issued=sum(row[7] for row in rows), forwards=sum(row[6] > 0 for row in rows),
                rounds=len({row[0] for row in rows}), purpose="diagnostic", sha=sha(path))
