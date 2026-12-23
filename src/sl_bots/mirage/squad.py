import copy
import struct
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .contract import read, save
from .manifest import read_split, verified_split
from .map_index import sha


class Squad(nn.Module):
    def __init__(self):
        super().__init__()
        self.seat = nn.Linear(32, 16)
        self.key = nn.Linear(16, 1, bias=False)
        self.memory = nn.GRU(16, 16, batch_first=True)
        self.team = nn.Linear(16, 6)
        self.role = nn.Linear(38, 5)
        self.goal = nn.Linear(43, 13)

    def forward(self, x, legal, hidden=None, actions=None):
        encoded = self.seat(x).relu()
        weights = self.key(encoded).masked_fill(x[..., :1] == 0, -1e4).softmax(-2)
        history, hidden = self.memory((encoded * weights).sum(-2), hidden)
        plan = self.team(history).masked_fill(~legal, -1e4)
        picked = plan.argmax(-1) if actions is None else actions[0]
        cue = torch.cat((history, F.one_hot(picked, 6)), -1)
        state = torch.cat((encoded, cue.unsqueeze(-2).expand(*encoded.shape[:-1], 22)), -1)
        carrier = x[..., 10:11] > .5
        only = torch.arange(5, device=x.device) == 0
        role = self.role(state).masked_fill(carrier != only, -1e4)
        assignment = role.argmax(-1) if actions is None else actions[1]
        goal = self.goal(torch.cat((state, F.one_hot(assignment, 5)), -1))
        return (plan, role, goal), hidden


def partition(run, name, device):
    with np.load(run/f"derived/squad-{name}.npz") as data:
        boundaries = np.cumsum(data["lengths"])[:-1]
        def pad(field, fill=0):
            parts = np.split(data[field], boundaries)
            return pad_sequence([torch.from_numpy(p) for p in parts], batch_first=True,
                                padding_value=fill).to(device)
        x, legal, plan, labels = pad("x"), pad("legal"), pad("plan", -1), pad("labels", -1)
    if not torch.isfinite(x).all() or not legal.gather(-1, plan.clamp_min(0).unsqueeze(-1))[plan >= 0].all():
        raise ValueError("invalid observation or action mask")
    return x, legal, plan, labels[..., 0], labels[..., 1]


@torch.no_grad()
def evaluate(model, data):
    x, legal, *targets = data
    outputs, _ = model(x, legal)
    results = {}
    for name, out, y in zip(("team", "role", "goal"), outputs, targets):
        scores = out[y >= 0].cpu()
        true = y[y >= 0].cpu()
        predicted = scores.argmax(-1)
        correct = predicted == true
        count = scores.size(-1)
        results[name] = dict(n=len(true), top1=correct.float().mean().item(),
                             top3=(scores.topk(3).indices == true[:, None]).any(-1).float().mean().item(),
                             nll=F.cross_entropy(scores, true).item(),
                             observed=true.bincount(minlength=count).tolist(),
                             predicted=predicted.bincount(minlength=count).tolist())
        if name == "goal":
            results[name]["move_top1"] = correct[true < 12].float().mean().item()
        if name == "role":
            results[name]["noncarrier_top1"] = correct[true != 0].float().mean().item()
    first = (x[:, 0, 0, 1] == 1) & (x[:, 0, 0, 17] < 1/115) & (targets[0][:, 0] >= 0)
    y = targets[0][first, 0].cpu()
    pred = outputs[0][first, 0].cpu().argmax(-1)
    results["opening_t"] = dict(n=len(y), hits=int((pred == y).sum()),
                                observed=y.bincount(minlength=6).tolist(),
                                predicted=pred.bincount(minlength=6).tolist())
    return results


def export(model, path):
    values = torch.cat([p.detach().flatten() for p in model.parameters()]).cpu().numpy()
    if len(values) != 3045 or not np.isfinite(values).all():
        raise ValueError("unexpected squad weights")
    raw = values.astype("<f4").tobytes()
    with path.open("xb") as f:
        f.write(struct.pack("<III", 0x32514453, len(values), zlib.crc32(raw)))
        f.write(raw)
    return sha(path)


def resume_actor(run, previous):
    lineage = read(run/"inputs/lineage.json")
    old, new = read_split(previous), read_split(run)
    if (lineage["parent"] != previous.name or lineage["old_split"] != old["sha"]
            or lineage["split"] != new["sha"] or not all(m in new["train"] for m in old["train"])):
        raise ValueError("incompatible training split")
    for part in ("validation", "test"):
        name = f"squad-{part}.npz"
        if old[part] != new[part] or sha(run/"derived"/name) != lineage["inputs"][name]:
            raise ValueError("held-out split changed")
    folder = previous/"models/v2"
    path = folder/"mappo2.pt"
    info = read(folder/"mappo2.json")
    if info["purpose"] != "test_only" or sha(path) != info["checkpoint"]:
        raise ValueError("parent checkpoint drift")
    return torch.load(path, map_location="cpu", weights_only=True)["actor"], info["checkpoint"]


def fit(train_data, validation, epochs, initial):
    device = train_data[0].device
    torch.manual_seed(7)
    model = Squad().to(device)
    if initial is not None:
        model.load_state_dict(initial)
    lr = .002 if initial is not None else .009
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    print(torch.cuda.get_device_name(), train_data[0].shape, flush=True)
    weights = []
    for y, classes, power in zip(train_data[2:], (6, 5, 13), (.15, .35, .55)):
        counts = y[y >= 0].cpu().bincount(minlength=classes).clamp_min(1)
        weights.append((counts.float()/counts.max()).pow(-power).clamp_max(12).to(device))
    best = float("inf")
    curve = []
    for epoch in range(1, epochs+1):
        for idx in torch.randperm(len(train_data[0]), device=device).split(40):
            x, legal, *y = [field[idx] for field in train_data]
            outputs, _ = model(x, legal)
            loss = sum(scale*F.cross_entropy(logits.reshape(-1, logits.size(-1)), t.reshape(-1),
                                             weight=w, ignore_index=-1)
                       for scale, logits, t, w in zip((1., .35, .65), outputs, y, weights))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if epoch % 4 and epoch != epochs:
            continue
        report = evaluate(model, validation)
        item = dict(epoch=epoch, metrics=report)
        curve.append(item)
        score = sum(report[name]["nll"]*scale for name, scale in zip(("team", "role", "goal"), (1., .35, .65)))
        print(epoch, round(score, 4), [round(report[n]["top1"], 4) for n in ("team", "role", "goal")],
              report["opening_t"]["predicted"], flush=True)
        if score < best:
            best = score
            state = copy.deepcopy(dict(actor=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch))
            best_report = report
        elif epoch-state["epoch"] >= 32:
            break
    return state, dict(score=best, validation=best_report, curve=curve, lr=lr, epoch=state["epoch"])


def train(run, epochs=160, previous=None):
    verified_split(run)
    if not torch.cuda.is_available():
        raise RuntimeError("local GPU required")
    device = "cuda"
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(3)
    candidates = {"scratch": None}
    parent = None
    if previous is not None:
        candidates["resume"], parent = resume_actor(run, previous)
    train_data = partition(run, "train", device)
    validation = partition(run, "validation", device)
    results = {}
    best = float("inf")
    for name, initial in candidates.items():
        print("training", name, flush=True)
        candidate, report = fit(train_data, validation, epochs, initial)
        results[name] = report
        if report["score"] < best:
            best = report["score"]
            state = candidate
            selected = name
    model = Squad()
    out = run/"models/v2"
    out.mkdir(exist_ok=True)
    with (out/"bc.pt").open("xb") as f:
        torch.save(state, f)
    model.load_state_dict(state["actor"])
    digest = export(model, out/"squad.bin")
    save(out/"bc.json", dict(purpose="test_only", seed=7, device=torch.cuda.get_device_name(),
                             checkpoint=sha(out/"bc.pt"), policy=digest, epoch=state["epoch"],
                             inputs={p.name: sha(p) for p in (run/"derived").glob("squad-*.npz")},
                             selected=selected, parent=parent, trials=results, validation=results[selected]["validation"]))
    print("frozen", state["epoch"], digest, selected, results[selected]["validation"], flush=True)
