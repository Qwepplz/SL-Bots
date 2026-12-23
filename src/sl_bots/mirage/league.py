import struct
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .contract import read, save
from .evaluate import read_trace
from .manifest import verified_split
from .map_index import sha
from .outcomes import align, coordination, replay_rounds
from .squad import Squad, evaluate, export, partition

ZONES = (0, 1, 9, 10, 14, 15)


def segments(log, side):
    a = log["rows"]
    selected = a[a[:, 1] == side]
    if len(selected):
        yield from np.split(selected, np.flatnonzero(selected[:, 26])[1:])


def decode(blob, policies):
    if len(blob) < 36:
        raise ValueError("short header")
    magic, start, end, winner, n, serial, history, actor, rival = struct.unpack_from("<9I", blob)
    if (magic != 0x33504C53 or (actor, rival) != policies or winner not in (2, 3)
            or history not in ((2, 3) if rival else (0,))
            or not 0 < n <= 240 or len(blob) != 36+748*n):
        raise ValueError("wrong policy or invalid round")
    a = np.frombuffer(blob, "<i4", offset=36).reshape(n, 187)
    if a[0, 0] < start or a[-1, 0] > end or (np.diff(a[:, 0]) <= 0).any():
        raise ValueError("timestamp")
    last = {}
    for r in a:
        tick, side, mask, plan, used = map(int, r[:5])
        if (side not in (2, 3) or (tick-start) % 128 != 33*(side-2)
                or r[26] != (side not in last or tick-last[side] > 153)
                or not 0 <= plan < 6 or not mask & (1 << plan) or not mask & 8 or mask > 63):
            raise ValueError("policy timing or illegal plan")
        last[side] = tick
        x = r[27:].view("<f4").reshape(5, 32)
        count = int((x[:, 0] == 1).sum())
        if (not count or not np.isfinite(x).all() or not np.isfinite(r[15:26].view("<f4")).all()
                or not (x[:count, 0] == 1).all() or (x[count:] != 0).any()
                or not (x[:count, 1] == (side == 2)).all() or not 0 <= used < 1 << count
                or (r[5:15] < 0).any() or (r[5:10] >= 5).any() or (r[10:15] >= 13).any()
                or ((r[5:5+count] == 0) != (x[:count, 10] == 1)).any()):
            raise ValueError("invalid seat or action")
    return dict(start=start, end=end, winner=winner, serial=serial, history=history, rows=a)


def batches(logs, outcomes, offset, opponent, device):
    samples = []
    for log, outcome in zip(logs, outcomes):
        rows = log["rows"]
        for side in (2, 3):
            if (side == log["history"]) != opponent:
                continue
            other = rows[rows[:, 1] != side]
            for a in segments(log, side):
                ticks = a[:, 0]
                x = a[:, 27:].view("<f4").reshape(-1, 5, 32)
                context = np.zeros((len(a), 64), np.float32)
                context[:, :32] = x.sum(1)/5
                for i, tick in enumerate(ticks):
                    j = np.searchsorted(other[:, 0], tick)-1
                    if j >= 0 and tick-other[j, 0] <= 128:
                        context[i, 32:] = other[j, 27:].view("<f4").reshape(5, 32).sum(0)/5
                legal = a[:, 2:3] & (1 << np.arange(6)) != 0
                used = a[:, 4:5] & (1 << np.arange(5)) != 0
                actions = a[:, 3:15].astype(np.int64)
                returns = np.array([coordination(outcome, side, ZONES[r[3]], int(r[0])-offset) for r in a],
                                   dtype=np.float32)
                samples.append((x, legal, actions, used, a[:, 15:26].view("<f4"), context, returns))
    if not samples:
        return None
    return [pad_sequence([torch.from_numpy(s.copy()) for s in col], batch_first=True).to(device)
            for col in zip(*samples)]


def likelihood(model, data):
    x, legal, actions = data[:3]
    picks = actions[..., 0], actions[..., 2:7], actions[..., 7:12]
    scores, _ = model(x, legal, actions=picks)
    return [s.log_softmax(-1).gather(-1, a.unsqueeze(-1)).squeeze(-1) for s, a in zip(scores, picks)]


@torch.no_grad()
def verify(model, data):
    if data is None:
        return dict(team=0, seats=0, max_error=0.)
    plan, role, goal = likelihood(model, data)
    actual = torch.cat((plan.unsqueeze(-1), role, goal), -1)
    alive = data[0][..., 0] > 0
    valid = data[1].any(-1)
    active = torch.cat((valid.unsqueeze(-1), alive, alive), -1)
    err = (actual-data[4]).abs()[active].max().item()
    if not err <= 1e-4:
        raise ValueError(f"server log probability drift {err}")
    return dict(team=int(valid.sum()), seats=int(data[3].sum()), max_error=err)


def step(actor, critic, opt, data):
    _, legal, _, used, old, context, returns = data
    valid = legal.any(-1)
    curve = []
    for _ in range(4):
        plan, role, goal = likelihood(actor, data)
        values = critic(context).squeeze(-1)
        advantage = returns-values.detach()
        def clipped(delta, adv, mask):
            ratio = delta.exp()
            gain = torch.minimum(ratio*adv, ratio.clamp(.9, 1.1)*adv)
            return -(gain*mask).sum()/mask.sum().clamp_min(1)
        team = clipped(plan-old[..., 0], advantage, valid)
        personal = clipped(role+goal-old[..., 1:6]-old[..., 6:], advantage.unsqueeze(-1), used)
        value = (values-returns).square()[valid].mean()
        opt.zero_grad(set_to_none=True)
        (team+personal+.5*value).backward()
        nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], .5, error_if_nonfinite=True)
        opt.step()
        curve.append(dict(team=team.item(), personal=personal.item(), value=value.item()))
    return curve

def policy(folder, name, device):
    meta = read(folder/f"{name}.json")
    path = folder/f"{name}.pt"
    weights = folder/("squad.bin" if name == "bc" else f"{name}.bin")
    if meta["checkpoint"] != sha(path) or meta["policy"] != sha(weights):
        raise ValueError("weight drift")
    state = torch.load(path, map_location="cpu", weights_only=True)
    actor = Squad()
    actor.load_state_dict(state["actor"])
    raw = torch.cat([p.detach().flatten() for p in actor.parameters()]).numpy().tobytes()
    if raw != weights.read_bytes()[12:]:
        raise ValueError("checkpoint and export mismatch")
    return actor.to(device), state, zlib.crc32(raw)


def timing(source, logs):
    totals = []
    summary = []
    for i, log in enumerate(logs, 1):
        path = source/f"trace-{i}.bin"
        report = read_trace(path)
        a = np.frombuffer(path.read_bytes(), "<i4", offset=16).reshape(-1, 14)
        if report["dropped"] or report["gaps"] or (a[:, 0] != log["serial"]).any():
            raise ValueError("missing trace or serial mismatch")
        if a[0, 1] != log["start"] or a[-1, 1] not in (log["end"], log["end"]-1):
            raise ValueError(f"trace boundaries {a[0, 1], a[-1, 1], log['start'], log['end']}")
        summary.append(report)
        totals.append(a[:, 8:].view("<f4")*1000)
    ms = np.concatenate(totals)
    return dict(rounds=summary, frames=len(ms), mean=float(ms[:, 0].mean()),
                quantiles=np.quantile(ms[:, 0], [.99, .999, 1], method="higher").tolist(),
                over=int((ms[:, 0] > 1).sum()), dispatch_over=int((ms[:, 4] > 1).sum()),
                score_max=float(ms[:, 3].max()))

def train(run, stage):
    verified_split(run)
    if not torch.cuda.is_available():
        raise ValueError("local GPU required")
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(4)
    torch.manual_seed(7)
    model_dir = run/"models/v2"
    resume = stage == "league"
    parent, name = ("mappo1", "mappo2") if resume else ("bc", "mappo1")
    source = run/"checks"/stage if resume else run/"checks"
    device = "cuda"
    actor, state, actor_crc = policy(model_dir, parent, device)
    other, rival_crc = None, 0
    if resume:
        other, _, rival_crc = policy(model_dir, "bc", device)
    logs = []
    files = {}
    for path in (source/"rollouts").glob("round-*.bin"):
        logs.append(decode(path.read_bytes(), (actor_crc, rival_crc)))
        files[path.name] = sha(path)
    logs.sort(key=lambda a: a["start"])
    replay = source/f"{stage}.dem"
    outcomes = replay_rounds(replay, run/"inputs/ordinary.json")
    offset = align(logs, outcomes)
    perf = timing(source, logs)
    batch = batches(logs, outcomes, offset, False, device)
    history = batches(logs, outcomes, offset, True, device)
    counts = verify(actor, batch)
    frozen = verify(other, history)
    if not counts["team"] or not counts["seats"] or (resume and not frozen["team"]):
        raise ValueError("missing rollout stream")
    print("verified", counts, frozen, "offset", offset, "timing", perf["quantiles"], flush=True)
    critic = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
    nn.init.zeros_(critic[-1].weight)
    nn.init.zeros_(critic[-1].bias)
    opt = torch.optim.AdamW([{"params": actor.parameters(), "lr": .00012},
                             {"params": critic.parameters(), "lr": .001}])
    if resume:
        critic.load_state_dict(state["critic"])
        opt.load_state_dict(state["optimizer"])
    curve = step(actor, critic, opt, batch)
    updates = int(next(iter(opt.state.values()))["step"])
    if updates != state.get("updates", 0)+len(curve):
        raise ValueError("optimizer step mismatch")
    valid = evaluate(actor, partition(run, "validation", device))
    path = model_dir/f"{name}.pt"
    with path.open("xb") as f:
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(),
                        optimizer=opt.state_dict(), updates=updates), f)
    digest = export(actor, model_dir/f"{name}.bin")
    save(model_dir/f"{name}.json", dict(purpose="test_only", device=torch.cuda.get_device_name(),
         checkpoint=sha(path), policy=digest, parent=sha(model_dir/f"{parent}.pt"),
         opponent=sha(model_dir/"bc.pt") if resume else None,
         updates=updates, reward="coordination_v2", replay=sha(replay), offset=offset, files=files, outcomes=outcomes,
         sides=[r["history"] for r in logs], current=counts, historical=frozen,
         timing=perf, curve=curve, validation=valid))
    print(name, digest, updates, curve[-1], valid["team"], valid["opening_t"], flush=True)
