"""Persistent tasks and deterministic per-tick command arbitration."""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
from .goal_contracts import (
    IdentityV4, DecisionIntentV4, TaskCommandV4, TaskKindV4, TaskStatusV4,
    UtilityStageV4, TaskFeedbackV4, RequestValidV4, RequestFlagsV4, validate_request,
)
from .goal_navigation import plan_route, update_route_feedback

MOVE, LOOK, BUTTONS, WEAPON, BUY = 1, 2, 4, 8, 16

@dataclass
class TaskStateV4:
    task_id: int
    intent: DecisionIntentV4
    installed_tick: int
    confirmed_tick: int
    decision_source_tick: int
    status: TaskStatusV4 = TaskStatusV4.RUNNING
    route: object | None = None
    deadline_tick: int | None = None
    frozen_since_tick: int | None = None
    reason: str = ""

    @property
    def goal_key(self): return self.intent.goal_key
    @property
    def kind(self): return self.intent.task

class TaskControllerV4:
    def __init__(self, graph, identity: IdentityV4):
        self.graph, self.identity = graph, identity
        self.state, self._next_id = None, 1

    def reset(self, identity):
        self.identity, self.state = identity, None
        self._next_id += 1

    def apply(self, intent: DecisionIntentV4, tick: int, source_tick: int | None = None) -> TaskStateV4:
        if intent.command == TaskCommandV4.KEEP and self.state is not None:
            self.state.confirmed_tick = tick
            self.state.decision_source_tick = tick if source_tick is None else source_tick
            self.state.intent = replace(self.state.intent, silent=intent.silent,
                engagement=intent.engagement, look_anchor_key=intent.look_anchor_key,
                weapon_select=intent.weapon_select, buy_action=intent.buy_action,
                reload=intent.reload, operation_id=intent.operation_id)
            return self.state
        status = TaskStatusV4.CANCELLED if intent.command == TaskCommandV4.CANCEL else TaskStatusV4.RUNNING
        if intent.command == TaskCommandV4.KEEP:
            intent = replace(intent,task=TaskKindV4.HOLD)
        self.state = TaskStateV4(self._next_id,intent,tick,tick,tick if source_tick is None else source_tick,status)
        self._next_id += 1
        return self.state

    def observe(self, context, tick: int) -> TaskFeedbackV4:
        if context.get("identity",self.identity) != self.identity:
            old_id = self.state.task_id if self.state else 0
            self.reset(context["identity"])
            return TaskFeedbackV4(old_id,TaskStatusV4.CANCELLED,"identity_changed")
        state = self.state
        if state is None: return TaskFeedbackV4(0,TaskStatusV4.CANCELLED,"no_task")
        if state.status in {TaskStatusV4.CANCELLED,TaskStatusV4.COMPLETED,TaskStatusV4.FAILED}:
            return TaskFeedbackV4(state.task_id,state.status,state.reason)
        kind = state.kind
        if context.get("frozen",False):
            if state.frozen_since_tick is None: state.frozen_since_tick=tick
        elif state.frozen_since_tick is not None:
            if state.deadline_tick is not None: state.deadline_tick+=tick-state.frozen_since_tick
            state.frozen_since_tick=None
        if context.get("bridge_task_id")==state.task_id and context.get("bridge_task_status") in {3,4}:
            state.status=TaskStatusV4(context["bridge_task_status"])
            return TaskFeedbackV4(state.task_id,state.status,"bridge_game_feedback")
        event = {TaskKindV4.PLANT:"bomb_planted_by",TaskKindV4.DEFUSE:"bomb_defused_by"}.get(kind)
        if event and context.get(event) == self.identity.userid and context.get("event_tick",-1)>=state.installed_tick and context.get("event_task_id")==state.task_id:
            state.status=TaskStatusV4.COMPLETED
            return TaskFeedbackV4(state.task_id,state.status,"game_event")
        if kind == TaskKindV4.UTILITY:
            stage = UtilityStageV4(context.get("utility_stage",UtilityStageV4.APPROACH))
            if context.get("utility_task_id") == state.task_id and stage in {UtilityStageV4.COMPLETED,UtilityStageV4.FAILED}:
                state.status = TaskStatusV4.COMPLETED if stage==UtilityStageV4.COMPLETED else TaskStatusV4.FAILED
                return TaskFeedbackV4(state.task_id,state.status,"utility_feedback",actual_utility_stage=stage)
        goal_key = state.goal_key
        goal_position = None
        if kind == TaskKindV4.FOLLOW:
            try: userid=int(goal_key.removeprefix("teammate:"))
            except (ValueError,AttributeError): userid=-1
            teammate=context.get("teammates",{}).get(userid)
            if not teammate or not teammate.get("alive",False):
                state.status=TaskStatusV4.FAILED
                return TaskFeedbackV4(state.task_id,state.status,"teammate_unavailable")
            target_area=teammate.get("nav_area_id")
            goal_key=next((key for key,a in self.graph.anchors.items() if a.area_id==target_area),None)
            goal_position=tuple(teammate["position"])
        if kind==TaskKindV4.UTILITY:
            action=context.get("utility_actions",{}).get(int(state.intent.goal_key.split(":")[-1])) if state.intent.goal_key else None
            if action is None or not action.available:
                state.status=TaskStatusV4.FAILED
                return TaskFeedbackV4(state.task_id,state.status,"utility_unavailable")
            goal_position=action.start_position
            goal_key=next((k for k,a in self.graph.anchors.items() if a.area_id==action.area_id),None)
        if kind==TaskKindV4.PLANT and goal_key and goal_key.startswith("bombsite:"):
            area_id=int(goal_key.split(":")[-1])
            goal_key=next((k for k,a in self.graph.anchors.items() if a.area_id==area_id),None)
        if kind==TaskKindV4.DEFUSE and context.get("bomb_position") is not None:
            goal_position=tuple(context["bomb_position"])
            area_id=min(self.graph.areas,key=lambda i:math.dist(self.graph.areas[i].center,goal_position))
            goal_key=next(k for k,a in self.graph.anchors.items() if a.area_id==area_id)
        if goal_key is None and kind==TaskKindV4.HOLD:
            return TaskFeedbackV4(state.task_id,TaskStatusV4.ARRIVED,"hold_current")
        if state.route is None or state.route.goal_key != goal_key:
            state.route=plan_route(self.graph,context.get("nav_area_id"),goal_key,
                                  state.intent.via_anchor_key,frozenset(context.get("blocked_edges",())))
        if goal_position is not None:
            state.route.goal_position=goal_position
            state.route.navigation_points=(*state.route.navigation_points[:-1],goal_position)
            state.route.waypoints=state.route.navigation_points[:3]
        pos=tuple(context["position"])
        requires = context.get("requires_movement", True)
        if kind == TaskKindV4.HOLD:
            requires=requires and math.dist(pos,state.route.goal_position)>32
        fb=update_route_feedback(state.route,pos,tick,{"task_id":state.task_id,"kind":kind,
                                                      "nav_area_id":context.get("nav_area_id"),"requires_movement":requires})
        if kind not in {TaskKindV4.HOLD,TaskKindV4.FOLLOW} and fb.status!=TaskStatusV4.FAILED:
            if state.deadline_tick is None:
                travel=max(state.route.estimated_time_s,fb.path_remaining/250.)
                if state.intent.silent: travel*=250./225.
                allowance={TaskKindV4.PLANT:8.,TaskKindV4.DEFUSE:15.}.get(kind,0.)
                if kind==TaskKindV4.UTILITY:
                    record=action.parsed_record
                    allowance=max(5.,len(record.frames)/128.+2. if record else 5.)
                state.deadline_tick=state.installed_tick+math.ceil(128*(2*travel+5.+allowance))
            if tick>=state.deadline_tick and not context.get("frozen",False) and not (kind==TaskKindV4.MOVE and fb.status==TaskStatusV4.ARRIVED):
                state.status=TaskStatusV4.FAILED; state.reason="task_timeout"
                return replace(fb,status=state.status,reason=state.reason)
        if fb.reason=="replan":
            old=state.route
            new=plan_route(self.graph,context.get("nav_area_id"),goal_key,state.intent.via_anchor_key,
                           frozenset(context.get("blocked_edges",())))
            new.replans=old.replans; new.history=old.history
            state.route=new
        if fb.status==TaskStatusV4.FAILED: state.status=fb.status; state.reason=fb.reason
        elif kind in {TaskKindV4.PLANT,TaskKindV4.DEFUSE,TaskKindV4.UTILITY} and fb.status==TaskStatusV4.ARRIVED:
            fb=replace(fb,status=TaskStatusV4.RUNNING,reason="await_game_feedback")
        return fb

@dataclass(frozen=True)
class GoalCommandProposalV4:
    world_move: tuple[float,float] = (0.,0.)
    relative_look: tuple[float,float] = (0.,0.)
    button_levels: int = 0
    pulse_requests: tuple[int,...] = ()
    weapon_request: int = -1
    buy_request: int = -1
    channel_mask: int = 0

@dataclass(frozen=True)
class ResolvedCommandV4:
    tick: int
    task_id: int
    forward: float
    side: float
    yaw: float
    pitch: float
    buttons: int
    weapon_select: int = -1
    buy_action: int = -1
    operation_result: int = 0
    override_mask: int = 0

def normalize_yaw(value):
    return (value+180.)%360.-180.

def world_to_source(world, final_yaw):
    angle=math.radians(final_yaw); x,y=world
    return x*math.cos(angle)+y*math.sin(angle), x*math.sin(angle)-y*math.cos(angle)

class CommandArbiterV4:
    def __init__(self, identity: IdentityV4, generation: int):
        self.identity,self.generation=identity,generation
        self.last_tick=-1; self.operations=set(); self.jumps=set()

    def reset(self, identity, generation):
        self.__init__(identity,generation)

    def resolve(self, request, tick, view_angles, *, combat=None, utility=None, context=None):
        validate_request(request,self.identity,tick,self.generation)
        if tick==self.last_tick: return None
        if tick<self.last_tick: raise ValueError("command ticks must be monotonic")
        self.last_tick=tick; context=context or {}
        mask=RequestValidV4(request.valid_mask); flags=RequestFlagsV4(request.flags)
        world=(request.move_world_x,request.move_world_y) if mask&RequestValidV4.MOVEMENT else (0.,0.)
        yaw,pitch=view_angles
        if mask&RequestValidV4.LOOK: yaw,pitch=request.desired_yaw,request.desired_pitch
        buttons,override=0,0
        kind=TaskKindV4(request.task_kind)
        exclusive=kind in {TaskKindV4.PLANT,TaskKindV4.DEFUSE,TaskKindV4.UTILITY}
        active_combat=not exclusive and bool(flags&RequestFlagsV4.VISIBLE_ENEMY) and context.get("visible_enemy",False)
        if combat and active_combat:
            if combat.channel_mask&LOOK:
                yaw,pitch=view_angles[0]+combat.relative_look[0],view_angles[1]+combat.relative_look[1]
            if combat.channel_mask&BUTTONS: buttons=combat.button_levels&(1|2048)
        if utility:
            if utility.channel_mask&MOVE: world=utility.world_move; override|=MOVE
            if utility.channel_mask&LOOK:
                yaw,pitch=view_angles[0]+utility.relative_look[0],view_angles[1]+utility.relative_look[1]; override|=LOOK
            if utility.channel_mask&BUTTONS: buttons=utility.button_levels; override|=BUTTONS
        plant=kind==TaskKindV4.PLANT and context.get("team")==2 and 14 in context.get("inventory",()) and context.get("in_bomb_zone",False)
        c4=plant and context.get("weapon_kind")=="c4"
        defuse=kind==TaskKindV4.DEFUSE and context.get("can_defuse",False)
        if plant or defuse:
            world=(0.,0.); yaw,pitch=view_angles
            buttons=(1 if c4 else 0) if plant else 32; override|=MOVE|LOOK|BUTTONS
        elif not utility:
            if context.get("weapon_kind")!="gun" or not active_combat or context.get("friendly_fire",False):
                if buttons&(1|2048): override|=BUTTONS
                buttons&=~(1|2048)
        locked_buttons=bool(plant or defuse or (utility and utility.channel_mask&BUTTONS))
        utility_move=bool(utility and utility.channel_mask&MOVE)
        stance=(2 if buttons&4 else (1 if buttons&131072 else 0)) if utility and utility.channel_mask&BUTTONS else request.stance
        if not utility_move and flags&RequestFlagsV4.SILENT and stance==0: stance=1
        if stance==1: buttons|=131072
        if stance==2: buttons|=4
        limit=450. if utility_move else (450.,225.,100.)[stance]
        length=math.hypot(*world)
        if length>limit:
            world=tuple(v*limit/length for v in world); override|=MOVE
        yaw=normalize_yaw(yaw); pitch=max(-89.,min(89.,pitch))
        forward,side=world_to_source(world,yaw)
        if mask&RequestValidV4.JUMP and request.jump_request_id>0 and request.jump_request_id not in self.jumps:
            self.jumps.add(request.jump_request_id)
            if not locked_buttons: buttons|=2
        weapon,buy,operation=(14 if plant and not c4 else -1),-1,0
        if weapon==14: override|=WEAPON
        if utility and utility.channel_mask&WEAPON and utility.weapon_request in context.get("inventory",()):
            weapon=utility.weapon_request; override|=WEAPON
        if not locked_buttons and not utility and mask&RequestValidV4.OPERATION and request.operation_id>0 and request.operation_id not in self.operations:
            self.operations.add(request.operation_id)
            if mask&RequestValidV4.BUY and request.buy_action in range(1,10) and context.get("can_buy",False):
                buy=request.buy_action; operation=2
            if mask&RequestValidV4.WEAPON and request.weapon_select in context.get("inventory",()):
                weapon=request.weapon_select; operation=2
            if flags&RequestFlagsV4.RELOAD and context.get("weapon_kind")=="gun" and context.get("can_reload",False):
                buttons|=8192; operation=2
        return ResolvedCommandV4(tick,request.task_id,forward,side,yaw,pitch,buttons,weapon,buy,operation,override)


# BotMimic binary v2 has no embedded tickrate; evidence is required separately.
@dataclass(frozen=True)
class UtilityFrameV4:
    buttons: int
    predicted_velocity: tuple
    predicted_angles: tuple
    reference_origin: tuple
    new_weapon: int
    additional_flags: int

@dataclass(frozen=True)
class ParsedUtilityRecordV4:
    record_sha256: str
    initial_position: tuple
    initial_angles: tuple
    required_weapon: int
    release_frame: int
    frames: tuple

def parse_utility_record(blob: bytes, *, tickrate, tickrate_evidence, map_name):
    import struct,hashlib
    if tickrate!=128 or not isinstance(tickrate_evidence,str) or not tickrate_evidence.strip() or map_name!="de_mirage":
        raise ValueError("verified original 128Tick de_mirage timeline required")
    cursor=0
    def read(fmt):
        nonlocal cursor
        size=struct.calcsize("<"+fmt)
        if cursor+size>len(blob): raise ValueError("truncated BotMimic record")
        values=struct.unpack_from("<"+fmt,blob,cursor); cursor+=size
        return values
    magic,version,_,name_length=read("IBiB")
    if magic!=0xdeadbeef or version!=2 or not 0<name_length<64:
        raise ValueError("BotMimic binary v2 header required")
    if cursor+name_length>len(blob): raise ValueError("truncated record name")
    cursor+=name_length
    initial=read("3f2fii"); position,angles=initial[:3],initial[3:5]
    count,bookmarks=initial[-2:]
    if not 0<count<=512 or not 0<=bookmarks<=512: raise ValueError("bounded utility record required")
    for _ in range(bookmarks):
        frame,teleport=read("ii")
        if not 0<=frame<count or teleport<0: raise ValueError("invalid bookmark")
        end=blob.find(b"\0",cursor,min(len(blob),cursor+64))
        if end<0: raise ValueError("invalid bookmark name")
        cursor=end+1
    frames=[]; released=-1; held=False; first_weapon=0; attack_ticks=0; first_pull=-1
    for i in range(count):
        values=read("ii3f3f2f3fiiii")
        buttons,impulse=values[:2]; floats=values[2:13]
        weapon,subtype,seed,flags=values[13:]
        if not all(math.isfinite(v) for v in floats) or flags&~7 or (i>0 and flags):
            raise ValueError("nonfinite frame or non-initial teleport unavailable")
        if impulse or subtype or buttons&~(1|2|4|32|2048|131072|8|16|512|1024):
            raise ValueError("unsupported utility command fields")
        for bit in (1,2,4):
            if flags&bit:
                snapshot=read("3f") # diagnostic snapshots are never execution output
                if not all(math.isfinite(v) for v in snapshot): raise ValueError("invalid diagnostic snapshot")
        if weapon:
            if i==0: first_weapon=weapon
            elif weapon!=first_weapon: raise ValueError("mid-throw weapon replacement unavailable")
        pulling=bool(buttons&(1|2048))
        if pulling:
            if first_pull<0: first_pull=i
            held=True; attack_ticks+=1
            if attack_ticks>128: raise ValueError("throw exceeds bounded cancellation completion")
        if held and not pulling and released<0: released=i
        if released>=0 and pulling: raise ValueError("multiple throws require separate actions")
        frames.append(UtilityFrameV4(buttons,values[5:8],values[8:10],values[10:13],weapon,flags))
    if cursor!=len(blob) or released<0 or count-first_pull>128 or first_weapon not in {4,9,24,51,52,53}:
        raise ValueError("invalid utility record length, release or grenade weapon")
    if not all(math.isfinite(v) for v in (*position,*angles)): raise ValueError("invalid initial geometry")
    return ParsedUtilityRecordV4(hashlib.sha256(blob).hexdigest(),position,angles,first_weapon,released,tuple(frames))

@dataclass(frozen=True)
class UtilityActionV4:
    id: int
    area_id: int
    start_position: tuple
    start_angles: tuple
    start_velocity: tuple
    stance: int
    tolerance: dict
    effect_region: dict
    record_sha256: str | None
    parsed_record: ParsedUtilityRecordV4 | None
    available: bool
    unavailable_reason: str

@dataclass(frozen=True)
class UtilityCatalogV4:
    sha256: str
    bsp_sha256: str
    nav_sha256: str
    actions: dict
    groups: dict

def load_utility_catalog(path, expected_hash: str) -> UtilityCatalogV4:
    from pathlib import Path
    import hashlib,json,re
    path=Path(path); blob=path.read_bytes()
    digest=hashlib.sha256(blob).hexdigest()
    if digest!=expected_hash: raise ValueError("utility catalog hash mismatch")
    raw=json.loads(blob)
    def sha(value):
        if not isinstance(value,str) or not re.fullmatch("[0-9a-f]{64}",value):
            raise ValueError("full SHA256 required")
        return value
    if (raw.get("schema")!="utility-catalog-v4" or raw.get("purpose")!="test_only" or
        raw.get("map")!="de_mirage" or raw.get("tickrate")!=128 or raw.get("executor_abi")!=4):
        raise ValueError("V4 test_only Mirage 128Tick utility catalog required")
    bsp,nav=sha(raw.get("bsp_sha256")),sha(raw.get("nav_sha256"))
    entries=raw.get("actions")
    if not isinstance(entries,list) or len(entries)>4032: raise ValueError("bounded complete action catalog required")
    def vector(value,length):
        if not isinstance(value,(list,tuple)) or len(value)!=length or any(
            isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or abs(v)>=100000 for v in value):
            raise ValueError("finite utility geometry required")
        return tuple(float(v) for v in value)
    def read_bound_file(name,expected):
        bound=Path(name)
        if not bound.is_absolute(): bound=path.parent/bound
        data=bound.read_bytes()
        if hashlib.sha256(data).hexdigest()!=sha(expected): raise ValueError("utility source hash mismatch")
        return data
    actions={}
    for entry in entries:
        uid,area=entry.get("id"),entry.get("area_id")
        if type(uid)!=int or uid<1 or uid in actions or type(area)!=int or area<1:
            raise ValueError("unique stable utility/action area ID required")
        position=vector(entry.get("start_position"),3); angles=vector(entry.get("start_angles"),2)
        velocity=vector(entry.get("start_velocity"),3); stance=entry.get("stance")
        if type(stance)!=int or stance not in range(3) or type(entry.get("available"))!=bool:
            raise ValueError("explicit stance and availability required")
        tolerance=entry.get("tolerance",{})
        if set(tolerance)!={"xy","z","angle","velocity"} or any(
            isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in tolerance.values()):
            raise ValueError("finite nonnegative start tolerances required")
        region=entry.get("effect_region",{}); center=vector(region.get("center"),3); radius=region.get("radius")
        if isinstance(radius,bool) or not isinstance(radius,(float,int)) or not math.isfinite(radius) or radius<=0:
            raise ValueError("effect region must be defined before trials")
        available=entry["available"]; parsed=None; reason="original_timeline_unverified"; record_hash=entry.get("record_sha256")
        evidence=entry.get("tickrate_evidence"); timeline_valid=False; validation_valid=False
        if evidence and entry.get("tickrate")==128:
            record_blob=read_bound_file(entry["record"],record_hash)
            proof=json.loads(read_bound_file(evidence,entry.get("evidence_sha256")))
            parsed=parse_utility_record(record_blob,tickrate=128,tickrate_evidence=evidence,map_name=raw["map"])
            ticks=proof.get("command_ticks",[])
            timeline_valid=(proof.get("schema")=="utility-timeline-v4" and proof.get("purpose")=="test_only" and
                proof.get("source") in {"goal-teacher-capture-v4","verified-original-capture-v4"} and
                proof.get("map")=="de_mirage" and proof.get("bsp_sha256")==bsp and proof.get("nav_sha256")==nav and
                proof.get("record_sha256")==record_hash and proof.get("tickrate")==128 and
                len(ticks)==len(parsed.frames) and all(type(t)==int for t in ticks) and
                all(b==a+1 for a,b in zip(ticks,ticks[1:])))
            if parsed.initial_position!=position or parsed.initial_angles!=angles:
                raise ValueError("catalog start differs from recorded start")
            reason="perturbation_trials_unverified"
            if entry.get("validation"):
                report=json.loads(read_bound_file(entry["validation"],entry.get("validation_sha256")))
                trials=report.get("trials",[]); identities=set()
                for trial in trials:
                    identity=tuple(trial.get(k) for k in ("epoch","userid","life_id","source_tick"))
                    if any(type(v)!=int or v<0 for v in identity) or identity in identities:
                        raise ValueError("unique real trial identity required")
                    identities.add(identity)
                eligible=[t for t in trials if t.get("within_tolerance") is True]
                validation_valid=(report.get("schema")=="utility-validation-v4" and report.get("purpose")=="test_only" and
                    report.get("executor_abi")==4 and report.get("action_id")==uid and
                    report.get("record_sha256")==record_hash and report.get("bsp_sha256")==bsp and
                    report.get("nav_sha256")==nav and report.get("tolerance")==tolerance and
                    report.get("effect_region")==region and len(eligible)>=100 and
                    sum(t.get("legal_released") is True and t.get("effect_observed") is True for t in eligible)/max(len(eligible),1)>=0.95 and
                    sum(t.get("effect_observed") is True for t in eligible)/max(len(eligible),1)>=0.95 and
                    not any(t.get("within_tolerance") is False and t.get("accepted") is True for t in trials))
        if available and not (timeline_valid and validation_valid): raise ValueError("available action lacks real timeline or >=100 passing perturbation trials")
        if not validation_valid and any(tolerance.values()): raise ValueError("unvalidated start tolerances must remain exact")
        actions[uid]=UtilityActionV4(uid,area,position,angles,velocity,stance,dict(tolerance),
            {"center":center,"radius":float(radius)},record_hash,parsed,available,"" if available else reason)
    ids=sorted(actions)
    groups={f"utility-group:{i//63}":tuple(ids[i:i+63]) for i in range(0,len(ids),63)}
    return UtilityCatalogV4(digest,bsp,nav,actions,groups)
