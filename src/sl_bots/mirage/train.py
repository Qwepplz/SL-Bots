import platform
import time
from collections import defaultdict

import numpy as np
import pyarrow
import pyarrow.parquet as pq
import torch
import yaml

from .contract import CONFIG, digest, read, save
from .map_index import sha
from .model import Ranker, marginal_loss
from .observations import SCHEMA


def checked_partitions(run, expected):
    manifest = read(run / "inputs/split.json")
    parts = [manifest[k] for k in ("train", "validation", "test")]
    if digest(parts) != expected or manifest["sha"] != expected or not all(parts):
        raise ValueError("split identity mismatch")
    for field in ("match_group", "match_sha"):
        ids = [row[field] for part in parts for row in part]
        if len(set(ids)) != len(ids):
            raise ValueError("overlapping split")
    return manifest


def training_files(run, manifest):
    files = []
    for key in ("train", "validation"):
        paths = sorted((run / "derived/groups" / key).glob("*.parquet"))
        if {p.stem for p in paths} != {r["match_sha"] for r in manifest[key]}:
            raise ValueError("partition drift")
        files.extend(paths)
    return files


def normalize(x, fields, stats):
    for name, (mean, std) in stats["normalization"].items():
        if name in fields:
            index = fields.index(name)
            col = x[..., index]
            valid = x[..., fields.index(SCHEMA.metadata[name][3])] > 0
            x[..., index] = np.where(valid, (col - mean) / std, 0)
    return x


def tensors(rows, stats, device):
    n = len(rows)
    s = np.array([r["state"] for r in rows], np.float32)
    c = np.zeros((n, 32, 32), np.float32)
    legal = np.zeros((n, 32), bool)
    pos = np.zeros_like(legal)
    w = np.zeros(n, np.float32)
    for i, r in enumerate(rows):
        k = len(r["keys"])
        c[i, :k], legal[i, :k], pos[i, :k] = r["candidates"], r["legal"], r["positive"]
        weights = [stats["class_weights"].get(key.split(":")[0], 1)
                   for key, yes in zip(r["keys"], r["positive"]) if yes]
        w[i] = r["confidence"] * sum(weights) / max(len(weights), 1)
    normalize(s, SCHEMA.state_fields, stats)
    normalize(c, SCHEMA.candidate_fields, stats)
    return tuple(torch.as_tensor(x, device=device) for x in (s, c, legal, pos, w))


def load_groups(files, stats, device, limit=None):
    result = {}
    for path in files:
        modes = defaultdict(list)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for r in batch.to_pylist():
                if r["match_sha"] != path.stem:
                    raise ValueError("partition content mismatch")
                if r["confidence"] > 0:
                    modes[r["mode"]].append(r)
            if limit and sum(map(len, modes.values())) >= limit:
                break
        for mode, rows in modes.items():
            result[path.parent.name, path.stem, mode] = tensors(rows, stats, device)
    return result


def loss(model, batch):
    s, c, legal, positive, weight = batch
    return marginal_loss(model(s, c, legal), positive, legal, weight)


def train(run, device, seeds, smoke):
    if "microsoft" not in platform.release().lower() or device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("WSL GPU required")
    config = yaml.safe_load((CONFIG / "train.yaml").read_text())
    root = run / "models"
    root.mkdir(exist_ok=True)
    stats = read(run / "derived/stats.json")
    files = training_files(run, checked_partitions(run, stats["split"]))
    if stats["features"] != SCHEMA.sha:
        raise ValueError("feature drift")
    size = config["batch_size"]
    identity = dict(stats=digest(stats), files={f.stem: sha(f) for f in files}, config=config,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    hip=torch.version.hip, python=platform.python_version(), numpy=np.__version__,
                    pyarrow=pyarrow.__version__, yaml=yaml.__version__,
                    assets={k: sha(run / "derived" / k) for k in ("map.json", "utility.json")})
    if smoke:
        data = load_groups(files[:1], stats, device, size)
        batch = tuple(torch.cat(parts)[:size] for parts in zip(*data.values()))
        if len(batch[0]) != size:
            raise ValueError("short batch")
        model = Ranker().to(device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = loss(model, batch)
        value.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not value.isfinite() or not all(x.is_cuda for x in batch):
            raise ValueError("invalid GPU batch")
        if not all(p.is_cuda and p.grad.is_cuda and p.grad.isfinite().all() for p in model.parameters()):
            raise ValueError("invalid gradient")
        save(root / "smoke.json", dict(identity=identity, elapsed=elapsed, loss=value.item()))
        return
    if not stats["map_verified"] or read(root / "smoke.json")["identity"] != identity:
        raise ValueError("verified map and matching GPU smoke required")
    if seeds != config["seeds"]:
        raise ValueError("all frozen seeds required")
    groups = load_groups(files, stats, device)
    train_sets = [v for k, v in groups.items() if k[0] == "train"]
    validation = [v for k, v in groups.items() if k[0] == "validation"]
    if len(validation) < 2 or not train_sets:
        raise ValueError("missing partition")
    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        dest = root / f"seed-{seed}"
        dest.mkdir()
        model = Ranker(config["dropout"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                weight_decay=config["weight_decay"])
        best, stale, curve = float("inf"), 0, []
        for epoch in range(config["epochs"]):
            model.train()
            training = []
            for _ in range(0, sum(len(v[0]) for v in train_sets), size):
                opt.zero_grad()
                losses = []
                for data in train_sets:
                    idx = torch.randint(len(data[0]), (size // len(train_sets),), device=device)
                    losses.append(loss(model, [x[idx] for x in data]))
                value = torch.stack(losses).mean()
                value.backward()
                opt.step()
                training.append(value.detach())
            model.eval()
            with torch.no_grad():
                score = torch.stack([loss(model, v) for v in validation]).mean().item()
            curve.append(dict(epoch=epoch, train=torch.stack(training).mean().item(), validation=score))
            if score < best:
                best, stale = score, 0
                torch.save(model.state_dict(), dest / "best.pt")
            else:
                stale += 1
                if stale >= config["patience"]:
                    break
        save(dest / "curve.json", curve)
        results.append((best, seed))
    median = sorted(results)[1][0]
    seed = min(i for v, i in results if v == median)
    save(root / "frozen.json", dict(identity=identity, validation=results, seed=seed,
                                    model=sha(root / f"seed-{seed}/best.pt"), tolerance=0.0001))
