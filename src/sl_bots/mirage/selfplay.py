import copy
import hashlib
import math
import platform
import struct

import numpy as np
import torch

from .contract import read, save
from .evaluate import load_frozen
from .export import export_bundle
from .map_index import sha
from .observations import SCHEMA
from .outcomes import align, replay_files, replay_rounds, shape
from .train import normalize


def read_round(blob, batch):
    info, steps = decode_round(blob, batch)
    return (info["start"], info["serial"]), info["winner"], steps


def decode_round(blob, batch, history=None):
    if len(blob) < 56:
        raise ValueError("short rollout")
    magic, start, end, winner, count, serial, identity = struct.unpack_from("<6i32s", blob)
    if magic not in (0x31504C53, 0x32504C53) or identity != batch or not 0 < count <= 240:
        raise ValueError("rollout version or policy mismatch")
    if not 0 < start < end or winner not in (2, 3):
        raise ValueError("invalid round")
    pos = 56
    opponent = 0
    if magic == 0x32504C53:
        if len(blob) < 92:
            raise ValueError("short opponent header")
        opponent, other = struct.unpack_from("<i32s", blob, pos)
        if opponent not in (2, 3) or other != history or other == batch:
            raise ValueError("opponent identity mismatch")
        pos += 36
    steps = []
    previous = start - 1
    for _ in range(count):
        if len(blob) < pos + 408:
            raise ValueError("truncated decision")
        tick, side, n, choice, zone, logp = struct.unpack_from("<5if", blob, pos)
        if not previous < tick <= end or side not in (2, 3) or not 2 <= n <= 6 or not 0 <= choice < n:
            raise ValueError("invalid decision")
        if not math.isfinite(logp) or logp > 0 or zone not in (0, 1, 9, 10, 14, 15):
            raise ValueError("invalid action")
        previous = tick
        pos += 24
        size = 96 + 32*n
        if len(blob) < pos + 4*size:
            raise ValueError("truncated features")
        raw = np.frombuffer(blob, "<f4", size, pos)
        pos += size*4
        if not np.isfinite(raw).all() or raw[0] != 1 or raw[side] != 1 or raw[5]:
            raise ValueError("invalid observation")
        features = raw[96:].reshape(n, 32)
        action = features[choice]
        if not (action[5] and zone == 10 or action[4] and zone == 9 or
                zone in (0, 1) and action[side] and action[12+zone] or
                zone in (14, 15) and side == 2 and action[6] and action[zone-2]):
            raise ValueError("action mismatch")
        reward = 1.0 if side == winner else -1.0
        steps.append((raw[:96], features, choice, logp, reward, side, zone, tick))
    if pos != len(blob) or {s[5] for s in steps} != {2, 3}:
        raise ValueError("incomplete round")
    return dict(start=start, end=end, serial=serial, winner=winner, opponent=opponent), steps


def batch_tensors(steps, stats, device):
    states = np.stack([s[0] for s in steps])
    candidates = np.zeros((len(steps), 6, 32), dtype=np.float32)
    legal = np.zeros((len(steps), 6), dtype=bool)
    for i, (_, c, *_) in enumerate(steps):
        candidates[i, :len(c)] = c
        legal[i, :len(c)] = True
    normalize(states, SCHEMA.state_fields, stats)
    normalize(candidates, SCHEMA.candidate_fields, stats)
    return tuple(torch.as_tensor(x, device=device) for x in (
        states, candidates, legal, [s[2] for s in steps], [s[3] for s in steps],
        [s[4] for s in steps]))


def check_policy(actor, batch):
    states, candidates, legal, actions, logp, rewards = batch
    actor.eval()
    with torch.no_grad():
        ref = actor(states, candidates, legal).log_softmax(-1)
        error = (ref.gather(1, actions[:, None]).squeeze(1) - logp).abs().max().item()
        if not math.isfinite(error) or error > 1e-4:
            raise ValueError(f"behavior policy drift {error}")
    return error, ref


def critic_context(steps, stats, device):
    context = np.zeros((len(steps), 97), dtype=np.float32)
    for i, step in enumerate(steps):
        if step[8] is not None:
            state, age = step[8]
            context[i, :96] = state
            context[i, 96] = 1.0 - age / 384
    normalize(context[:, :96], SCHEMA.state_fields, stats)
    context[context[:, 96] == 0] = 0
    return torch.as_tensor(context, device=device)


def update(actor, batch, context=None):
    error, ref = check_policy(actor, batch)
    states, candidates, legal, actions, logp, rewards = batch
    inputs = states if context is None else torch.cat([states, context], dim=1)
    critic = torch.nn.Sequential(torch.nn.Linear(inputs.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    critic.to(states.device)
    torch.nn.init.zeros_(critic[-1].weight)
    torch.nn.init.zeros_(critic[-1].bias)
    opt = torch.optim.AdamW([{"params": actor.parameters(), "lr": 2e-5},
                             {"params": critic.parameters(), "lr": 0.001}])
    curve = []
    for _ in range(4):
        log_probs = actor(states, candidates, legal).log_softmax(-1)
        ratio = (log_probs.gather(1, actions[:, None]).squeeze(1) - logp).exp()
        values = critic(inputs).squeeze(1)
        advantage = rewards - values.detach()
        policy = -torch.minimum(ratio * advantage, ratio.clamp(0.9, 1.1) * advantage).mean()
        kl = (ref.exp() * (ref.masked_fill(~legal, 0) - log_probs.masked_fill(~legal, 0))).sum(1).mean()
        value = (values - rewards).square().mean()
        loss = policy + 0.5 * value + 0.1 * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5,
                                       error_if_nonfinite=True)
        opt.step()
        curve.append(dict(policy=policy.item(), value=value.item(), kl=kl.item()))
    return error, curve


def collect_steps(source, identity, history=None, outcomes=None):
    logs = []
    for path in source.glob("round-*.bin"):
        info, rows = decode_round(path.read_bytes(), identity, history)
        info.update(file=path.name, sha=sha(path), decisions=len(rows))
        logs.append((info, rows))
    logs.sort(key=lambda pair: pair[0]["start"])
    matches = [m for m, _ in logs]
    if len({(m["start"], m["serial"]) for m in matches}) != len(matches):
        raise ValueError("duplicate round")
    offset = align(matches, outcomes) if outcomes is not None else None
    steps, opponents = [], []
    for i, (info, rows) in enumerate(logs):
        if outcomes is not None:
            info["replay"] = outcomes[i]
        before = len(steps)
        latest = {}
        for state, features, choice, logp, reward, side, zone, tick in rows:
            if outcomes is not None:
                reward = shape(outcomes[i], side, zone, tick-offset)
            dest = opponents if side == info["opponent"] else steps
            previous = latest.get(5-side)
            context = None
            if previous and tick - previous[1] < 384:
                context = previous[0], tick - previous[1]
            dest.append((state, features, choice, logp, reward, side, zone, tick, context))
            latest[side] = state, tick
        info["learner_steps"] = len(steps)-before
    return matches, steps, opponents, offset


def train_selfplay(run, source, replay=None, history=None, central_critic=False):
    if "microsoft" not in platform.release().lower() or not torch.cuda.is_available():
        raise RuntimeError("WSL GPU required")
    model, stats, frozen = load_frozen(run)
    graph = read(run / "derived/map.json")
    utility = read(run / "derived/utility.json")
    assets = export_bundle(model, stats, graph, utility)
    identity = assets["model"][116:148]
    if any((run / "models/bundle" / (name + ".bin")).read_bytes() != data for name, data in assets.items()):
        raise ValueError("bundle differs from frozen policy")
    other = None
    if history:
        prior = read(history / "report.json")
        weights = history / "candidate.pt"
        if prior["parent"] != frozen["model"] or sha(weights) != prior["model"]:
            raise ValueError("different history lineage")
        opponent = copy.deepcopy(model)
        opponent.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        other = export_bundle(opponent, stats, graph, utility)["model"][116:148]
    outcomes = replay_rounds(replay, run / "inputs/ordinary.json") if replay else None
    matches, steps, opponents, offset = collect_steps(source, identity, other, outcomes)
    if len(matches) < 2 or len(steps) < 16:
        raise ValueError("need two complete rounds and 16 decisions for smoke training")
    opponent_error = None
    if opponents:
        opponent_error, _ = check_policy(opponent.cuda(), batch_tensors(opponents, stats, "cuda"))
    torch.manual_seed(7)
    context = critic_context(steps, stats, "cuda") if central_critic else None
    error, curve = update(model.cuda(), batch_tensors(steps, stats, "cuda"), context)
    stage = "ppo_coordination" if replay else "ppo_smoke"
    if central_critic:
        stage += "_central"
    key = hashlib.sha256(stage.encode() + b"".join(bytes.fromhex(m["sha"]) for m in matches))
    dest = run / "models/selfplay" / key.hexdigest()[:16]
    dest.mkdir(parents=True)
    output = dest / "candidate.pt"
    torch.save(model.cpu().state_dict(), output)
    report = dict(purpose="test_only", stage=stage, parent=frozen["model"], batch=identity.hex(),
                  model=sha(output), rounds=matches, actions=len(steps), max_logp_error=error, curve=curve,
                  history=other.hex() if opponents else None, history_actions=len(opponents),
                  history_logp_error=opponent_error, tick_offset=offset, central_critic=central_critic,
                  context_steps=sum(s[8] is not None for s in steps) if central_critic else 0)
    if replay:
        identity, arrow, events = replay_files(replay, run / "inputs/ordinary.json")
        report["evidence"] = {replay.name: identity, replay.stem + ".jsonl": sha(events),
                              replay.stem + ".arrow": sha(arrow)}
    save(dest / "report.json", report)
    print(dest, stage, len(matches), len(steps), len(opponents), error, opponent_error, curve[-1])
