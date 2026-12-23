from dataclasses import dataclass


def slot(tick):
    phase = tick % 128
    if phase in (0, 33):
        return "team", 2 if phase == 0 else 3
    phase %= 64
    if 2 <= phase <= 56 and (phase-2) % 6 == 0:
        return "bot", (phase-2)//6
    return None


@dataclass(frozen=True)
class DecisionTrace:
    owner: str
    generation: int
    reason: str
    goal: str | None


def policy_step(state, event):
    tick, seat = event["tick"], event["seat"]
    key = tuple(event.get(k) for k in ("map_epoch", "round_epoch", "team", "serial", "model"))
    epoch = key[:2]
    if event.get("over_budget"):
        state["cooldown"] = (epoch, tick + 128)
        for index, task in state.items():
            if isinstance(index, int) and index != seat and task.get("goal"):
                state[index] = dict(generation=task["generation"] + 1)
    blocked, until = state.get("cooldown", (None, 0))
    previous = state.get(seat, {})
    generation = previous.get("generation", 0)
    goal = previous.get("goal")
    reason = ""
    owner = "original"
    if event.get("playback") or event.get("c4"):
        owner = reason = "playback" if event.get("playback") else "c4"
    elif (event["map"] != "de_mirage" or not all(event.get(k) for k in
          ("live", "enabled", "ready", "bot", "alive", "thawed")) or any(event.get(k) for k in
          ("paused", "combat", "restoring", "over_budget"))):
        reason = "ineligible"
    elif epoch == blocked and tick < until:
        reason = "cooldown"
    elif goal and (key != previous["key"] or tick >= previous["expires"]):
        reason = "stale"
    if reason:
        generation += int(bool(goal))
        state[seat] = dict(generation=generation)
        return DecisionTrace(owner, generation, reason, None)
    if slot(tick) == ("bot", seat):
        new = event.get("goal")
        if goal and new and (tick-previous["issued"] < 128 or event.get("margin", 1) < 0.10):
            new = goal
        generation += int(goal != new)
        issued = previous.get("issued", tick) if goal == new else tick
        state[seat] = dict(generation=generation, issued=issued, expires=tick+128, goal=new, key=key)
        goal = new
    return DecisionTrace("policy" if goal else "original", generation, reason, goal)


def select_record(state, effect, deadline_tick):
    from math import dist

    side = state["team"]
    if any(state.get(k) for k in ("reservation", "c4", "playback", "scoped", "paused", "approach")):
        return -1
    if state.get("planted"):
        if side == 2:
            return -1
        deadline_tick = min(deadline_tick, state.get("retake_until", 0))
    choices = []
    for i, row in enumerate(state["records"]):
        if (row["team"] != side or row["effect"] != effect or row["kind"] not in state["inventory"]
                or (side, row["path"]) in state.get("used", ())):
            continue
        if any(dist(row["start"], p) <= 32 for p in state.get("starts", ())):
            continue
        if row["kind"] in ("smoke", "fire") and any(
                dist(row["target"], p) <= 64 for p in state.get("effects", ())):
            continue
        timing = [row.get(k) for k in ("eta", "prepare", "playback", "flight", "margin")]
        if any(t is None or t < 0 for t in timing):
            continue
        arrival = max(state["tick"] + sum(timing), row.get("earliest", 0))
        if arrival <= deadline_tick:
            choices.append((arrival, row["eta"], row["path"], i))
    return min(choices)[-1] if choices else -1


def first_frame(state, record, instance):
    if state.get("reservation") != (record, instance):
        return False
    key = state["team"], state["records"][record]["path"]
    used = state.setdefault("used", set())
    if key in used:
        return False
    used.add(key)
    return True


def choose(scores, seed, pro=False, urgent=False):
    from math import exp

    top = max(scores)
    order = sorted(range(len(scores)), key=lambda i: (0 if top-scores[i] <= 0.0001 else top-scores[i], i))
    if pro or urgent:
        return order[0]
    total = sum(exp(x-top) for x in scores)
    near = [i for i in order[:3] if (1-exp(scores[i]-top))/total <= 0.05]
    return near[((seed*1103515245 + 12345) & 0x7fffffff) % len(near)]



def policy_cases():
    base = dict(seat=0, live=True, enabled=True, ready=True, bot=True, alive=True,
                map="de_mirage", thawed=True, map_epoch=1, round_epoch=1, team=2)
    for tick, flags in [(1, {}), (2, dict(goal="A")), (66, dict(goal="B")), (67, {}),
                        (130, dict(goal="B")), (131, dict(c4=True)), (132, dict(playback=True)),
                        (194, dict(goal="A")), (195, dict(paused=True)), (258, dict(goal="B")),
                        (386, {}), (387, dict(restoring=True))]:
        yield dict(base, tick=tick, serial=11 if tick < 67 else 22, **flags)
