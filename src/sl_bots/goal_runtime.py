"""Nonblocking goal-control scheduler with original inference metadata."""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any
from queue import Queue, Full
from threading import Thread
import copy, math, random, struct, time
import numpy as np
from .goal_contracts import *
from .goal_tasks import TaskControllerV4, normalize_yaw
from .goal_navigation import build_anchor_catalog, build_goal_candidates


class _DecisionTraceWorkerV4:
    """Bounded FIFO capture; callback/file waits happen only on this worker."""
    def __init__(self,callback,capacity):
        if not isinstance(capacity,int) or capacity<1: raise ValueError("positive trace capacity required")
        self.callback=callback; self.queue=Queue(maxsize=capacity)
        self.error=None; self.closed=False
        self.thread=Thread(target=self._run,name="slbots-goal-trace",daemon=True)
        self.thread.start()

    def submit(self,rows):
        if self.error is not None: return
        try: self.queue.put_nowait(copy.deepcopy(rows))
        except Full: self.error=RuntimeError("decision trace queue is full")

    def check(self):
        if self.error is not None:
            raise RuntimeError("decision trace capture is incomplete") from self.error

    def close(self):
        if not self.closed:
            self.closed=True
            self.queue.put(None)  # Shutdown runs outside the action loop.
            self.thread.join()
        self.check()

    def _run(self):
        while True:
            rows=self.queue.get()
            try:
                if rows is None: return
                if self.error is None:
                    for row in rows: self.callback(row)
            except Exception as error:
                if self.error is None: self.error=error
            finally: self.queue.task_done()

def observation_is_alive(obs):
    # Synthetic fixtures can carry an opaque core; live OBS1 has an alive bit.
    return obs.payload[:4]!=b"OBS1" or bool(obs.payload[26]&1)


@dataclass(frozen=True)
class MovementPredictionV4:
    move: tuple[int,int,int]
    stance: tuple[int,int,int]
    jump: tuple[int,int,int]

@dataclass(frozen=True)
class DecisionResultV4:
    intent: DecisionIntentV4
    hidden: Any

@dataclass(frozen=True)
class InferenceInputV4:
    identity: IdentityV4
    generation: int
    source_tick: int
    task_id: int
    observation: GoalObservationV2
    context: dict
    controller: Any
    feedback: TaskFeedbackV4
    hidden: Any
    revision: int = 0
    @property
    def userid(self): return self.identity.userid

@dataclass
class GoalBotStateV4:
    identity: IdentityV4
    controller: TaskControllerV4
    hidden: Any = None
    decision_tick: int | None = None
    movement_tick: int | None = None
    movement: MovementPredictionV4 | None = None
    feedback: TaskFeedbackV4 | None = None
    fallback: bool = False
    missing: deque = field(default_factory=deque)
    consecutive_missing: int = 0
    last_missing_tick: int = -2
    last_jump: bool = False
    last_operation_sent: int = 0
    movement_urgent: bool = False

class GoalRuntimeV4:
    def __init__(self,decision_policy,movement_policy,graph,config,*,generation=0,
                 executor=None,on_fallback=None,utility_catalog=None,package_hash=None,on_decision_trace=None,
                 decision_trace_capacity=128):
        self.policies={"decision":decision_policy,"movement":movement_policy}
        self.graph,self.config,self.generation=graph,config,generation
        self.package_hash=package_hash
        self.catalog=build_anchor_catalog(graph); self.utility_catalog=utility_catalog
        self.executor=executor or ThreadPoolExecutor(max_workers=2,thread_name_prefix="slbots-goal")
        self.on_fallback=on_fallback
        self._decision_trace=(_DecisionTraceWorkerV4(on_decision_trace,decision_trace_capacity)
            if on_decision_trace is not None else None)
        self.decision_events=()
        self.states={}; self.epoch=None; self.last_tick=-1; self.closed=False
        self.paused=False; self.suspended=False
        self._pending=[]; self._busy=set(); self._dispatch={}; self._nonce=0; self._revisions={}
        self.metrics={"late_dropped":0,"errors":0,"fallback":0,"requests":0,"step_ns":[]}

    def snapshot(self):
        if self.closed or self._pending: raise RuntimeError("snapshot requires a drained live runtime")
        states={}
        for uid,state in self.states.items():
            clone=copy.copy(state); clone.controller=copy.copy(state.controller)
            clone.controller.state=copy.deepcopy(state.controller.state)
            clone.hidden=copy.deepcopy(state.hidden); clone.feedback=copy.deepcopy(state.feedback)
            clone.missing=copy.deepcopy(state.missing); states[uid]=clone
        return {"schema":"goal-runtime-snapshot-v4","package_hash":self.package_hash,
            "graph_sha256":self.graph.sha256,"generation":self.generation,
            "frequencies":(self.config.decision_hz,self.config.movement_hz),
            "epoch":self.epoch,"last_tick":self.last_tick,"states":states,
            "paused":self.paused,"suspended":self.suspended,
            "dispatch":copy.deepcopy(self._dispatch),"revisions":copy.deepcopy(self._revisions),
            "python_rng":random.getstate(),"numpy_rng":np.random.get_state()}

    def restore(self,snapshot,*,current_identities):
        if self.closed or self._pending: raise RuntimeError("restore requires a drained live runtime")
        if (snapshot.get("schema")!="goal-runtime-snapshot-v4" or
            snapshot.get("package_hash")!=self.package_hash or snapshot.get("generation")!=self.generation or
            snapshot.get("graph_sha256")!=self.graph.sha256 or
            snapshot.get("frequencies")!=(self.config.decision_hz,self.config.movement_hz)):
            raise ValueError("runtime generation or dependency mismatch")
        identities=set(current_identities); self.states={}
        for uid,state in snapshot["states"].items():
            if state.identity not in identities or state.identity.epoch!=snapshot["epoch"]: continue
            clone=copy.copy(state); clone.controller=copy.copy(state.controller)
            clone.controller.graph=self.graph; clone.controller.state=copy.deepcopy(state.controller.state)
            clone.hidden=copy.deepcopy(state.hidden); clone.feedback=copy.deepcopy(state.feedback)
            clone.missing=copy.deepcopy(state.missing); self.states[uid]=clone
        self.epoch,self.last_tick=snapshot["epoch"],snapshot["last_tick"]
        self.paused=bool(snapshot.get("paused",False))
        self.suspended=bool(snapshot.get("suspended",False))
        self._dispatch=copy.deepcopy(snapshot["dispatch"])
        self._revisions=copy.deepcopy(snapshot["revisions"]); self._nonce+=1
        self._busy.clear()
        random.setstate(snapshot["python_rng"]); np.random.set_state(snapshot["numpy_rng"])

    def reset(self,identity_or_epoch):
        if isinstance(identity_or_epoch,IdentityV4):
            self.states.pop(identity_or_epoch.userid,None)
        else:
            self.epoch=int(identity_or_epoch); self.states.clear(); self.last_tick=-1
        # Running work keeps its busy slot and dispatch time until completion.
        # Identity metadata makes it ineligible for installation after this reset.
        if not isinstance(identity_or_epoch,IdentityV4): self._nonce+=1
        else: self._revisions[identity_or_epoch.userid]=self._revisions.get(identity_or_epoch.userid,0)+1

    def close(self):
        if self.closed: return
        self.closed=True
        for future,_,_,_ in self._pending: future.cancel()
        self.executor.shutdown(wait=True,cancel_futures=True)
        self._pending.clear(); self._busy.clear(); self.states.clear()
        if self._decision_trace is not None: self._decision_trace.close()

    def check_decision_trace(self):
        if self._decision_trace is not None: self._decision_trace.check()

    def _fallback(self,state,reason):
        if state.fallback: return
        state.fallback=True
        self.metrics["fallback"]+=1
        if self.on_fallback: self.on_fallback(state.identity,reason)

    def _drain(self,tick,phase):
        retained=[]
        for future,kind,frames,nonce in self._pending:
            if not future.done():
                retained.append((future,kind,frames,nonce)); continue
            for frame in frames: self._busy.discard((frame.userid,kind))
            try: results=future.result()
            except Exception:
                self.metrics["errors"]+=len(frames); continue
            if not isinstance(results,dict):
                self.metrics["errors"]+=len(frames); continue
            for frame in frames:
                state=self.states.get(frame.userid)
                age=tick-frame.source_tick
                expired=age>128 if kind=="decision" else age>=48
                if (nonce!=self._nonce or frame.revision!=self._revisions.get(frame.userid,0) or
                    not state or state.identity!=frame.identity or
                    self.generation!=frame.generation or expired or
                    state.controller.state.task_id!=frame.task_id or state.fallback):
                    self.metrics["late_dropped"]+=1; continue
                result=results.get(frame.userid)
                if result is None:
                    self.metrics["errors"]+=1; continue
                if kind=="decision":
                    if not isinstance(result,DecisionResultV4):
                        self.metrics["errors"]+=1; continue
                    before=state.controller.state.task_id; previous_source=state.decision_tick
                    state.controller.apply(result.intent,tick,frame.source_tick)
                    state.hidden=result.hidden; state.decision_tick=frame.source_tick
                    self.decision_events+=({**asdict(frame.identity),"generation":frame.generation,
                        "revision":frame.revision,"source_tick":frame.source_tick,"accepted_tick":tick,
                        "previous_source_tick":previous_source,"phase":phase,"input_task_id":frame.task_id,
                        "input_installed_tick":frame.controller.installed_tick,
                        "input_intent":asdict(frame.controller.intent),
                        "task_id":state.controller.state.task_id,"intent":asdict(result.intent),
                        "installed_intent":asdict(state.controller.state.intent)},)
                    if state.controller.state.task_id!=before:
                        state.movement=None; state.movement_tick=None
                        state.movement_urgent=True; state.last_jump=False
                else:
                    if not isinstance(result,MovementPredictionV4) or not self._valid_movement(result):
                        self.metrics["errors"]+=1; continue
                    state.movement=result; state.movement_tick=frame.source_tick
        self._pending=retained

    @staticmethod
    def _valid_movement(result):
        return all(len(v)==3 and all(isinstance(x,int) and 0<=x<limit for x in v)
                   for v,limit in ((result.move,17),(result.stance,3),(result.jump,2)))

    def _schedule(self,kind,frames,tick,events):
        interval=self.config.decision_interval_ticks if kind=="decision" else self.config.movement_interval_ticks
        ready=[]
        for frame in frames:
            state=self.states[frame.userid]; key=(frame.userid,kind)
            if state.fallback or key in self._busy: continue
            last=self._dispatch.get(key)
            urgent=((kind,frame.userid) in events or (kind=="movement" and state.movement_urgent) or
                    (state.decision_tick is None if kind=="decision" else state.movement_tick is None))
            elapsed=float("inf") if last is None else tick-last
            if elapsed<self.config.hard_min_ticks or (elapsed<interval and not urgent): continue
            self._dispatch[key]=tick; self._busy.add(key); ready.append(frame)
            if kind=="movement": state.movement_urgent=False
        if ready:
            try:
                future=self.executor.submit(self.policies[kind].infer,tuple(ready))
            except Exception:
                self.metrics["errors"]+=len(ready)
                for frame in ready: self._busy.discard((frame.userid,kind))
                return
            self._pending.append((future,kind,tuple(ready),self._nonce))

    def _contexts(self,batch):
        result={}
        for obs in batch.records:
            position=tuple(float(x) for x in struct.unpack_from("<3h",obs.payload,14))
            ctx={"identity":IdentityV4(batch.epoch,obs.userid,obs.life_id),"position":position,
                 "nav_area_id":obs.nav_area_id if obs.context_valid_mask&ContextValidV4.NAV else None,
                 "frozen":obs.payload[:4]==b"OBS1" and bool(obs.payload[42]&StageFlagsV4.FROZEN),
                 "teammates":{},"goal_positions":{},
                 "utility_actions":self.utility_catalog.actions if self.utility_catalog else {}}
            ctx["requires_movement"]=not ctx["frozen"]
            if obs.context_valid_mask&ContextValidV4.TASK:
                ctx.update(bridge_task_id=obs.task_id,bridge_task_status=obs.task_status)
            if obs.context_valid_mask&ContextValidV4.BOMB and obs.bomb_known_flags&2:
                ctx["bomb_position"]=obs.bomb_position
            if obs.context_valid_mask&ContextValidV4.UTILITY:
                ctx.update(utility_stage=obs.utility_stage,utility_task_id=obs.task_id)
            result[obs.userid]=ctx
        for obs in batch.records:
            for other in batch.records:
                if other.userid!=obs.userid and other.payload[6]==obs.payload[6] and other.payload[10]>0:
                    result[obs.userid]["teammates"][other.userid]={
                        "alive":True,"nav_area_id":result[other.userid]["nav_area_id"],
                        "position":result[other.userid]["position"]}
        return result

    def _frames(self,batch,contexts):
        result=[]
        for obs in batch.records:
            state=self.states[obs.userid]
            feedback=state.controller.observe(contexts[obs.userid],batch.server_tick)
            state.feedback=feedback
            # Snapshot the task; a worker must never inspect later mutable state.
            task=replace(state.controller.state)
            if task.route:
                task.route=replace(task.route)
            result.append(InferenceInputV4(state.identity,self.generation,batch.server_tick,
                        task.task_id,obs,contexts[obs.userid],task,feedback,state.hidden,
                        self._revisions.get(obs.userid,0)))
        return result

    def step(self,batch,control_events=(),*,count_missing=True):
        self.decision_events=()
        if self.closed: raise RuntimeError("goal runtime closed")
        if batch.record_type!="observation": raise ValueError("observation batch required")
        if len(batch.records)>10 or len({o.userid for o in batch.records})!=len(batch.records):
            raise ValueError("unique <=10 bot roster required")
        start=time.perf_counter_ns()
        if self.epoch!=batch.epoch:
            if batch.server_tick<self.last_tick: self._dispatch.clear()
            self.reset(batch.epoch)
        tick=batch.server_tick
        if tick<=self.last_tick: return ()
        self.last_tick=tick
        events=set()
        for event in control_events:
            if isinstance(event,dict):
                if event.get("kind") in self.policies: events.add((event["kind"],event.get("userid")))
                if event.get("kind")=="reset": self.reset(event.get("identity",batch.epoch))
            else:
                from .get5_control import Get5ControlEventType as E
                if event.epoch!=batch.epoch: continue
                if event.event_type==E.RULES_VALIDATED and event.get5_state==3:
                    self.reset(batch.epoch); self.paused=False; self.suspended=False
                elif event.event_type in {E.ROUND_START,E.GOING_LIVE,E.LIVE,E.BACKUP_RESTORE}:
                    self.reset(batch.epoch); self.suspended=False
                elif event.event_type==E.PAUSE:
                    self.reset(batch.epoch); self.paused=True
                elif event.event_type==E.RESUME:
                    self.reset(batch.epoch); self.paused=False
                elif event.event_type in {E.ROUND_END,E.MAP_END,E.SERIES_END}:
                    self.reset(batch.epoch); self.suspended=True
        if self.paused or self.suspended: return ()
        batch=replace(batch,records=tuple(o for o in batch.records if observation_is_alive(o)))
        contexts=self._contexts(batch)
        active={o.userid for o in batch.records}
        for uid in set(self.states)-active:
            del self.states[uid]
            self._revisions[uid]=self._revisions.get(uid,0)+1
        for obs in batch.records:
            identity=contexts[obs.userid]["identity"]
            state=self.states.get(obs.userid)
            if state is None or state.identity!=identity:
                controller=TaskControllerV4(self.graph,identity)
                controller.apply(DecisionIntentV4(),tick)
                self.states[obs.userid]=GoalBotStateV4(identity,controller)
        self._drain(tick,"before_decision")
        frames=self._frames(batch,contexts)
        self._schedule("decision",frames,tick,events)
        self._drain(tick,"after_decision")
        frames=self._frames(batch,contexts)
        self._schedule("movement",frames,tick,events)
        self._drain(tick,"after_movement")
        requests=[]
        for obs in batch.records:
            state=self.states[obs.userid]
            if state.fallback: continue
            request=self._request(state,obs,contexts[obs.userid],tick)
            if request is None and count_missing:
                if state.last_missing_tick!=tick-1: state.consecutive_missing=0
                state.consecutive_missing+=1; state.last_missing_tick=tick; state.missing.append(tick)
                while state.missing and tick-state.missing[0]>=128: state.missing.popleft()
                if state.consecutive_missing>=8 or len(state.missing)>=16: self._fallback(state,"missing_window")
            elif request is not None:
                state.consecutive_missing=0; requests.append(request)
        self.metrics["requests"]+=len(requests)
        if self._decision_trace is not None:
            self._decision_trace.submit(tuple({"schema":"goal-decision-trace-v4","purpose":"test_only",
                "epoch":batch.epoch,"userid":obs.userid,"life_id":obs.life_id,
                "generation":self.generation,"source_tick":tick,
                "events":[e for e in self.decision_events if e["userid"]==obs.userid]} for obs in batch.records))
        self.metrics["step_ns"].append(time.perf_counter_ns()-start)
        return tuple(requests)

    def _request(self,state,obs,context,tick):
        if state.decision_tick is None or tick-state.decision_tick>128 or state.movement_tick is None or tick-state.movement_tick>=48:
            return None
        task=state.controller.state; intent=task.intent
        terminal=task.status in {TaskStatusV4.CANCELLED,TaskStatusV4.FAILED,TaskStatusV4.COMPLETED}
        if terminal:
            intent=replace(intent,task=TaskKindV4.HOLD,goal_key=None)
            task=replace(task,intent=intent,route=None)
        horizon=min((tick-state.movement_tick)//16,2)
        prediction=state.movement
        move,stance,jump=prediction.move[horizon],prediction.stance[horizon],prediction.jump[horizon]
        speed=(450.,225.,100.)[stance]
        if intent.silent and stance==0: stance,speed=1,225.
        angle=(move-1)*math.tau/16
        x,y=(0.,0.) if move==0 else (speed*math.cos(angle),speed*math.sin(angle))
        if terminal: x=y=0.; jump=0
        if state.feedback and state.feedback.status==TaskStatusV4.ARRIVED: x=y=0.
        if context.get("frozen",False): x=y=0.; jump=0
        yaw,pitch=struct.unpack_from("<2h",obs.payload,20)
        yaw=normalize_yaw(yaw/10.); pitch/=10.
        goal=task.route.goal_position if task.route else context["position"]
        kind=GoalKindV4.ANCHOR; goal_id=-1; utility_id=-1
        if intent.task==TaskKindV4.FOLLOW:
            kind=GoalKindV4.TEAMMATE; goal_id=int(intent.goal_key.split(":")[-1])
        elif intent.task==TaskKindV4.UTILITY:
            kind=GoalKindV4.UTILITY; utility_id=int(intent.goal_key.split(":")[-1]); goal_id=utility_id
        elif intent.task==TaskKindV4.PLANT: kind=GoalKindV4.BOMBSITE
        elif intent.task==TaskKindV4.DEFUSE: kind=GoalKindV4.BOMB
        if task.route and kind not in {GoalKindV4.TEAMMATE,GoalKindV4.UTILITY}:
            goal_id=task.route.goal_area
        look_key=intent.look_anchor_key
        look=self.graph.anchors.get(look_key)
        point=look.position if look else (task.route.waypoints[0] if task.route and task.route.waypoints else None)
        if point:
            dx,dy,dz=(point[i]-context["position"][i] for i in range(3))
            yaw=normalize_yaw(math.degrees(math.atan2(dy,dx)))
            pitch=max(-89.,min(89.,-math.degrees(math.atan2(dz,math.hypot(dx,dy)))))
        self._nonce_jump=getattr(self,"_nonce_jump",0)
        jump_id=0
        if jump and not state.last_jump:
            self._nonce_jump+=1; jump_id=self._nonce_jump
        state.last_jump=bool(jump)
        flags=int(RequestFlagsV4.VISIBLE_ENEMY if intent.engagement=="visible_enemy" else RequestFlagsV4.HOLD_FIRE)
        if intent.silent: flags|=RequestFlagsV4.SILENT
        valid=int(RequestValidV4.TASK|RequestValidV4.MOVEMENT|RequestValidV4.GOAL|RequestValidV4.LOOK)
        if jump_id: valid|=RequestValidV4.JUMP
        weapon,buy,operation=-1,-1,0
        if intent.operation_id and intent.operation_id!=state.last_operation_sent:
            operation=intent.operation_id; state.last_operation_sent=operation; valid|=RequestValidV4.OPERATION
            if intent.weapon_select>=0: weapon=intent.weapon_select; valid|=RequestValidV4.WEAPON
            if intent.buy_action>=0: buy=intent.buy_action; valid|=RequestValidV4.BUY
            if intent.reload: flags|=RequestFlagsV4.RELOAD
        if kind==GoalKindV4.UTILITY: valid|=RequestValidV4.UTILITY
        request=GoalExecutionRequestV2(tick+1,tick,obs.userid,obs.life_id,self.generation,
                    task.task_id,state.decision_tick,state.movement_tick,intent.task,kind,goal_id,utility_id,
                    x,y,stance,jump_id,tick+1 if jump_id else -1,yaw,pitch,weapon,buy,int(flags),tuple(goal),
                    operation,task.route.route_id if task.route else 0,int(valid))
        validate_request(request,state.identity,tick+1,self.generation,packet_epoch=self.epoch)
        return request

@dataclass(frozen=True)
class CandidateObjectV4:
    key: str
    kind: GoalKindV4
    goal_id: int
    position: tuple
    area_id: int
    available: bool = True

class GoalTensorBuilderV4:
    def __init__(self,graph,utility_catalog=None):
        self.graph=graph; self.anchors=build_anchor_catalog(graph); self.utility_catalog=utility_catalog
        sites=[CandidateObjectV4(f"bombsite:{a.area_id}",GoalKindV4.BOMBSITE,a.area_id,a.position,a.area_id,
               graph.areas[a.area_id].standable) for a in sorted(graph.anchors.values(),key=lambda a:a.area_id)
               if a.place in {"BombsiteA","BombsiteB"}]
        self.bombsite_groups=[sites[i:i+64] for i in range(0,len(sites),64)]

    def candidates(self,frame):
        task,ctx=frame.controller,frame.context
        top=build_goal_candidates(None,ctx,task,self.anchors)
        groups=[]
        for region in top:
            local=build_goal_candidates(None,{**ctx,"region_key":region.key},task,self.anchors)
            groups.append([CandidateObjectV4(c.key,GoalKindV4.ANCHOR,c.area_id,c.position,c.area_id,c.available) for c in local])
        teammates=[CandidateObjectV4(f"teammate:{uid}",GoalKindV4.TEAMMATE,uid,
                    t["position"],t["nav_area_id"]) for uid,t in sorted(ctx.get("teammates",{}).items())]
        if teammates: groups.append(teammates)
        obs=frame.observation
        groups.extend(self.bombsite_groups)
        if obs.context_valid_mask&ContextValidV4.BOMB and obs.bomb_known_flags&2:
            area=min(self.graph.areas,key=lambda i:math.dist(self.graph.areas[i].center,obs.bomb_position))
            groups.append([CandidateObjectV4("bomb:0",GoalKindV4.BOMB,0,obs.bomb_position,area)])
        if self.utility_catalog:
            for group in self.utility_catalog.groups.values():
                actions=[self.utility_catalog.actions[key] for key in group]
                groups.append([CandidateObjectV4(f"utility:{a.id}",GoalKindV4.UTILITY,a.id,a.start_position,a.area_id,a.available) for a in actions])
        if len(groups)>64 or any(len(g)>64 for g in groups):
            raise ValueError("combined typed catalog exceeds complete two-level coverage")
        return groups or [[]]

    def build(self,frames):
        count=len(frames)
        obs=np.asarray([np.frombuffer(f.observation.payload,dtype=np.uint8) for f in frames],dtype=np.float32)/255.
        context=np.zeros((count,32),np.float32); goal=np.zeros((count,32),np.float32)
        path=np.zeros((count,3,8),np.float32); path_mask=np.zeros((count,3),bool)
        feedback=np.zeros((count,16),np.float32); hidden=np.zeros((count,256),np.float32)
        groups=[self.candidates(f) for f in frames]
        region_count=max(len(g) for g in groups); local_count=max(1,max((len(x) for g in groups for x in g),default=0))
        candidates=np.zeros((count,region_count,local_count+1,16),np.float32)
        candidate_mask=np.zeros((count,6,region_count,local_count+1),bool)
        for b,f in enumerate(frames):
            o,t,ctx,fb=f.observation,f.controller,f.context,f.feedback
            pos=np.asarray(ctx["position"],np.float32); route=t.route
            target=np.asarray(route.goal_position if route else pos,np.float32)
            goal[b,int(t.kind)]=1.; goal[b,6:9]=(target-pos)/4096.; goal[b,9:12]=target/4096.
            goal[b,12]=t.intent.silent; goal[b,13]=t.intent.engagement=="visible_enemy"
            goal[b,14:17]=np.asarray(o.eye_offset)/128.; goal[b,17:20]=np.asarray(o.self_velocity_world)/450.
            goal[b,20:24]=[bool(o.context_valid_mask&v) for v in (ContextValidV4.NAV,ContextValidV4.EYE,ContextValidV4.VELOCITY,ContextValidV4.TASK)]
            goal[b,24]=o.operation_result/3.; goal[b,25]=route is not None
            goal[b,26]=(f.source_tick-o.decision_source_tick)/128. if o.context_valid_mask&ContextValidV4.MODEL_TICKS else 1.
            goal[b,27]=(f.source_tick-o.movement_source_tick)/48. if o.context_valid_mask&ContextValidV4.MODEL_TICKS else 1.
            feedback[b,int(fb.status)]=1.; feedback[b,6]=fb.path_remaining/4096.; feedback[b,7]=fb.blocked_duration/5.
            feedback[b,8+int(fb.actual_utility_stage)]=1.
            context[b,0]=o.context_valid_mask/2047.
            context[b,1]=o.money/16000. if o.context_valid_mask&ContextValidV4.MONEY else 0.
            context[b,2:6]=[(o.inventory_mask>>(8*i)&255)/255. for i in range(4)]
            context[b,6:10]=[(o.bomb_known_flags>>i)&1 for i in range(4)]
            context[b,10:13]=(np.asarray(o.bomb_position)-pos)/4096. if o.bomb_known_flags&2 else 0.
            context[b,13:16]=np.asarray(o.self_velocity_world)/450.
            context[b,16+int(t.kind)]=1.; context[b,22]=int(fb.status)/5.; context[b,23]=o.operation_result/3.
            context[b,24:26]=goal[b,26:28]; context[b,26:29]=(target-pos)/4096.
            context[b,29]=ctx["nav_area_id"] is not None; context[b,30]=(ctx["nav_area_id"] or 0)/65535.
            context[b,31]=fb.blocked_duration/5.
            if f.hidden is not None: hidden[b]=np.asarray(f.hidden,dtype=np.float32)
            if route:
                for i,p in enumerate(route.waypoints[:3]):
                    path[b,i,:3]=(np.asarray(p)-pos)/4096.; path_mask[b,i]=True
                    offset=route.waypoint_offset+i
                    path[b,i,3]=(route.portal_widths[offset] if offset<len(route.portal_widths) else 32.)/128.
                    constraint=route.constraints[offset] if offset<len(route.constraints) else "walk"
                    for k,name in enumerate(("crouch","jump","ladder","drop")): path[b,i,4+k]=constraint==name
            for r,group in enumerate(groups[b]):
                for l,c in enumerate(group):
                    feature=candidates[b,r,l+1]
                    feature[int(c.kind)]=1.; feature[5:8]=(np.asarray(c.position)-pos)/4096.
                    feature[8:11]=np.asarray(c.position)/4096.; feature[11]=c.area_id/65535.
                    feature[12]=c.goal_id/65535.; feature[13]=c.available; feature[14]=c.key==t.goal_key; feature[15]=len(group)/64.
                    eligible=[]
                    if c.kind==GoalKindV4.ANCHOR: eligible=[0,1]
                    if c.kind==GoalKindV4.TEAMMATE: eligible=[2]
                    if c.kind==GoalKindV4.UTILITY: eligible=[3]
                    if c.kind==GoalKindV4.BOMBSITE and o.payload[6]==2 and o.bomb_known_flags&4: eligible=[4]
                    if c.kind==GoalKindV4.BOMB and o.payload[6]==3 and o.bomb_known_flags&3==3: eligible=[5]
                    for kind in eligible: candidate_mask[b,kind,r,l+1]=c.available
                if group:
                    candidates[b,r,0]=candidates[b,r,1:len(group)+1].mean(0)
                    candidate_mask[b,:,r,0]=candidate_mask[b,:,r,1:].any(-1)
        return {"observation":obs,"context":context,"candidates":candidates,"candidate_mask":candidate_mask,
                "hidden":hidden,"goal_context":goal,"path_points":path,"path_mask":path_mask,"feedback":feedback},groups

class TorchGoalPolicyV4:
    def __init__(self,model,builder,kind,*,device="cpu"):
        self.model=model.eval().to(device); self.builder=builder; self.kind=kind; self.device=device

    def infer(self,frames):
        import torch
        arrays,groups=self.builder.build(frames)
        keys=("observation","context","candidates","candidate_mask","hidden") if self.kind=="decision" else (
              "observation","goal_context","path_points","path_mask","feedback")
        args=[torch.as_tensor(arrays[k],device=self.device) for k in keys]
        with torch.inference_mode(): out=self.model(*args)
        if self.kind=="movement":
            move=out.move_logits.argmax(-1).cpu().tolist(); stance=out.stance_logits.argmax(-1).cpu().tolist()
            jump=out.jump_logits.argmax(-1).cpu().tolist()
            return {f.userid:MovementPredictionV4(tuple(move[b]),tuple(stance[b]),tuple(jump[b])) for b,f in enumerate(frames)}
        values={name:value.detach().cpu().numpy() for name,value in vars(out).items()}
        return decode_decision_outputs(values,frames,groups)

def decode_decision_outputs(values,frames,groups):
    results={}
    for b,f in enumerate(frames):
        task=int(values["task_logits"][b].argmax()); command=TaskCommandV4(int(values["command_logits"][b].argmax()))
        r=int(values["region_logits"][b,task].argmax()); l=int(values["local_logits"][b,task,r].argmax())
        candidate=groups[b][r][l] if r<len(groups[b]) and l<len(groups[b][r]) else None
        if candidate is None or values["region_logits"][b,task,r]<-1e8:
            command,task,candidate=TaskCommandV4.KEEP,1,None
        if command==TaskCommandV4.CANCEL: task,candidate=1,None
        selected=candidate.key if candidate else None
        def optional_anchor(prefix):
            if prefix+"_none_logits" not in values or int(values[prefix+"_none_logits"][b].argmax())==0: return None
            region=int(values[prefix+"_region_logits"][b].argmax())
            local=int(values[prefix+"_local_logits"][b,region].argmax())
            c=groups[b][region][local] if region<len(groups[b]) and local<len(groups[b][region]) else None
            return c.key if c and c.kind==GoalKindV4.ANCHOR else None
        inv=f.observation.inventory_mask
        weapon_logits=values["weapon_logits"][b].copy()
        for i in range(1,17):
            if not inv&(1<<(i-1)): weapon_logits[i]=-1e9
        weapon=int(weapon_logits.argmax())-1
        buy_class=int(values["buy_logits"][b].argmax())
        buy=buy_class if buy_class else -1
        reload=bool(values["reload_logits"][b].argmax())
        operation=(f.source_tick+1) if weapon>=0 or buy>=0 or reload else 0
        intent=DecisionIntentV4(command,TaskKindV4(task),selected,optional_anchor("via"),
            bool(values["silent_logits"][b].argmax()),
            "visible_enemy" if values["engagement_logits"][b].argmax() else "hold_fire",
            optional_anchor("look"),weapon,buy,reload,operation)
        results[f.userid]=DecisionResultV4(intent,values["next_hidden"][b].copy())
    return results


class GoalReadyHandshakeV4:
    def __init__(self,name,package_hash,generation):
        import mmap,os
        if os.name!="nt": raise RuntimeError("Win32 readiness mapping required")
        if len(package_hash)!=64: raise ValueError("full package SHA256 required")
        self.digest=bytes.fromhex(package_hash); self.generation=generation
        self.mapping=mmap.mmap(-1,96,tagname=name+"_ready_v4")
    def revoke(self):
        struct.pack_into("<I",self.mapping,28,0)
    def read_state(self):
        values=struct.unpack("<8I32s32s",self.mapping[:])
        if (values[:4]!=(0x534c4734,4,4,2) or values[5]!=self.generation or
            values[6] not in (1,2) or values[8]!=self.digest):
            self.revoke()
            raise ValueError("server ABI/epoch/generation/full hash readiness mismatch")
        return values
    def confirm(self,epoch,*,advertise=True,allow_transition=False):
        values=self.read_state()
        if values[6]==2:
            self.revoke()
            if allow_transition: return False
            raise ValueError("server epoch transition is not committed")
        if values[4]!=epoch:
            self.revoke()
            if allow_transition: return False
            raise ValueError("server ABI/epoch/generation/full hash readiness mismatch")
        if advertise and (values[7]!=1 or values[9]!=self.digest):
            self.mapping[64:96]=self.digest
            struct.pack_into("<I",self.mapping,28,1)
        after=self.read_state()
        if after[:7]!=values[:7]:
            self.revoke()
            if allow_transition: return False
            raise ValueError("server epoch changed during readiness confirmation")
        return True
    def close(self):
        if self.mapping is not None:
            struct.pack_into("<I",self.mapping,28,0)
            self.mapping.close(); self.mapping=None


class Win32GoalTransportV4:
    def __init__(self,name,package,*,epoch,capacity=64):
        from .runtime import _Win32SharedMemoryRingV1
        from .get5_control import CONTROL_EVENT_SIZE
        if not package.live_ready: raise ValueError("synthetic navigation cannot control a live server")
        self.epoch=epoch; self.handshake=None; self.rings=[]; self.advertised=False
        self._epoch_mutex=None
        try:
            for suffix,size in (("_obs_v2",5156),("_act_v2",1316),("_ctl_v1",CONTROL_EVENT_SIZE)):
                self.rings.append(_Win32SharedMemoryRingV1(name+suffix,epoch=epoch,capacity=capacity,
                    packet_size=size,open_existing=True))
            import ctypes
            self._kernel=self.rings[0]._kernel32
            self._kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
            self._kernel.CreateMutexW.restype=ctypes.c_void_p
            self._kernel.ReleaseMutex.argtypes=[ctypes.c_void_p]
            self._kernel.ReleaseMutex.restype=ctypes.c_int
            self._epoch_mutex=self._kernel.CreateMutexW(None,False,name+"_epoch_v4")
            if not self._epoch_mutex: raise OSError(ctypes.get_last_error(),"CreateMutexW failed")
            # Discard observations queued while ONNX sessions were warming up.
            with self._epoch_guard() as locked:
                if not locked: raise RuntimeError("server epoch transition is busy during startup")
                while self.rings[0].try_read() is not None: pass
            self.handshake=GoalReadyHandshakeV4(name,package.sha256,package.metadata["generation"])
            self.handshake.confirm(epoch,advertise=False)
        except Exception:
            self.close(); raise
    @contextmanager
    def _epoch_guard(self):
        acquired=self._kernel.WaitForSingleObject(self._epoch_mutex,0)
        if acquired==0xFFFFFFFF:
            import ctypes
            raise OSError(ctypes.get_last_error(),"epoch mutex wait failed")
        locked=acquired in (0,0x80)
        try: yield locked
        finally:
            if locked: self._kernel.ReleaseMutex(self._epoch_mutex)
    def refresh_epoch(self):
        before=self.handshake.read_state()
        if before[6]==2:
            self.handshake.revoke(); self.advertised=False
            return None
        epochs={r.current_epoch() for r in self.rings}
        after=self.handshake.read_state()
        if after[:7]!=before[:7]:
            self.handshake.revoke(); self.advertised=False
            return None
        if epochs!={after[4]}: raise ValueError("V2/control epoch mismatch")
        epoch=after[4]
        if epoch!=self.epoch: self.advertised=False
        self.epoch=epoch
        if not self.handshake.confirm(epoch,advertise=self.advertised,allow_transition=True):
            self.advertised=False; return None
        return epoch
    def advertise_ready(self):
        with self._epoch_guard() as locked:
            if not locked or self.refresh_epoch() is None: return False
            self.advertised=self.handshake.confirm(self.epoch,allow_transition=True)
            return self.advertised
    def try_read_observation(self):
        with self._epoch_guard() as locked:
            if not locked: return None
            epoch=self.refresh_epoch()
            if epoch is None: return None
            packet=self.rings[0].try_read()
            if packet is None or self.refresh_epoch()!=epoch: return None
        result=decode_goal_batch(packet,record_type="observation")
        if result.epoch!=epoch: raise ValueError("stale observation epoch")
        return result
    def publish_action(self,requests,*,epoch,tick,sequence):
        packet=encode_goal_batch(requests,epoch=epoch,server_tick=tick,
            write_sequence=sequence,record_type="request")
        with self._epoch_guard() as locked:
            if not locked or self.refresh_epoch()!=epoch: return None
            index=self.rings[1].publish(packet)
            return index if self.refresh_epoch()==epoch else None
    def try_read_control(self):
        from .get5_control import Get5ControlEventV1
        with self._epoch_guard() as locked:
            if not locked: return None
            epoch=self.refresh_epoch()
            if epoch is None: return None
            packet=self.rings[2].try_read()
            if packet is None or self.refresh_epoch()!=epoch: return None
        return Get5ControlEventV1.unpack(packet)
    def wait_for_observation(self,timeout_ms):
        return self.rings[0].wait_for_data(timeout_ms)
    def close(self):
        if self.handshake is not None: self.handshake.close(); self.handshake=None
        for ring in self.rings: ring.close()
        self.rings.clear()
        if self._epoch_mutex:
            self._kernel.CloseHandle(self._epoch_mutex); self._epoch_mutex=None

class OrtGoalPolicyV4:
    def __init__(self,path,builder,kind,*,threads=2):
        import onnxruntime as ort
        from .goal_export import MOVEMENT_INPUTS,DECISION_INPUTS,MOVEMENT_OUTPUTS,DECISION_OUTPUTS
        self.builder,self.kind=builder,kind
        self.inputs=MOVEMENT_INPUTS if kind=="movement" else DECISION_INPUTS
        self.outputs=MOVEMENT_OUTPUTS if kind=="movement" else DECISION_OUTPUTS
        options=ort.SessionOptions(); options.intra_op_num_threads=threads; options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
        if tuple(x.name for x in self.session.get_inputs())!=self.inputs or tuple(x.name for x in self.session.get_outputs())!=self.outputs:
            raise ValueError("ORT V4 model input/output ABI mismatch")
    def infer(self,frames):
        arrays,groups=self.builder.build(frames)
        values=dict(zip(self.outputs,self.session.run(None,{k:arrays[k] for k in self.inputs})))
        if any(not np.isfinite(x).all() for x in values.values()): raise ValueError("nonfinite ORT result")
        if self.kind=="decision": return decode_decision_outputs(values,frames,groups)
        move=values["move_logits"].argmax(-1); stance=values["stance_logits"].argmax(-1)
        jump=values["jump_logits"].argmax(-1)
        return {f.userid:MovementPredictionV4(tuple(map(int,move[b])),tuple(map(int,stance[b])),
            tuple(map(int,jump[b]))) for b,f in enumerate(frames)}


def serve_goal_cli(args,config):
    import json,signal,threading
    from .goal_export import load_goal_package,validate_goal_python_sources,goal_example_inputs,MOVEMENT_INPUTS,DECISION_INPUTS
    from .goal_navigation import load_nav_graph
    from .goal_tasks import load_utility_catalog
    package=load_goal_package(args.package)
    if args.dry_run:
        print(json.dumps({"sha256":package.sha256,"purpose":"test_only","live_ready":package.live_ready})); return 0
    if not package.live_ready: raise ValueError("live nav-provider package required")
    validate_goal_python_sources(package)
    if not args.ipc_name or args.max_ticks<0: raise ValueError("explicit IPC name and nonnegative duration required")
    rates=package.metadata["runtime"]
    if rates["decision_hz"]!=config.decision_hz or rates["movement_hz"]!=config.movement_hz:
        raise ValueError("runtime configuration differs from full package")
    graph=load_nav_graph(package.file("nav_graph"),package.metadata["map"]["graph_sha256"])
    if graph.bsp_sha256!=package.metadata["map"]["bsp_sha256"] or graph.nav_sha256!=package.metadata["map"]["nav_sha256"]:
        raise ValueError("navigation map hash mismatch")
    utility=load_utility_catalog(package.file("utility"),package.metadata["files"]["utility"]["sha256"])
    if utility.bsp_sha256!=graph.bsp_sha256 or utility.nav_sha256!=graph.nav_sha256:
        raise ValueError("utility map hash mismatch")
    builder=GoalTensorBuilderV4(graph,utility)
    decision=OrtGoalPolicyV4(package.file("decision"),builder,"decision")
    movement=OrtGoalPolicyV4(package.file("movement"),builder,"movement")
    report=json.loads(package.file("numerics").read_text(encoding="utf-8"))
    if report.get("status")!="passed" or report.get("purpose")!="test_only":
        raise ValueError("FP32 numerical evidence required")
    for kind,policy,names in (("movement",movement,MOVEMENT_INPUTS),("decision",decision,DECISION_INPUTS)):
        evidence=report["models"][kind]
        if (evidence["status"]!="passed" or evidence["max_abs_error"]>1e-4 or
            evidence["onnx_sha256"]!=package.metadata["files"][kind]["sha256"]):
            raise ValueError("numerics/model hash mismatch")
        # Warm inference is complete before advertising peer readiness.
        values=policy.session.run(None,{k:v.numpy() for k,v in zip(names,goal_example_inputs(kind,10))})
        if any(not np.isfinite(x).all() for x in values): raise ValueError("nonfinite startup inference")
    stop=threading.Event()
    previous={s:signal.getsignal(s) for s in (signal.SIGINT,signal.SIGTERM)}
    for s in previous: signal.signal(s,lambda *_:stop.set())
    transport=None; runtime=None; trace=None; sequence=0; ticks=0; controls=[]
    try:
        if args.decision_trace is not None:
            args.decision_trace.parent.mkdir(parents=True,exist_ok=True)
            trace=args.decision_trace.open("x",encoding="utf-8",buffering=1)
        def record_decision(row):
            trace.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
        runtime=GoalRuntimeV4(decision,movement,graph,config,generation=package.metadata["generation"],
            utility_catalog=utility,package_hash=package.sha256,
            on_decision_trace=record_decision if trace is not None else None)
        transport=Win32GoalTransportV4(args.ipc_name,package,epoch=args.epoch,capacity=args.capacity)
        bootstrap_goal_runtime(runtime,transport,stop,sequence=sequence); sequence+=1; ticks+=1
        while not stop.is_set() and (not args.max_ticks or ticks<args.max_ticks):
            runtime.check_decision_trace()
            while (event:=transport.try_read_control()) is not None: controls.append(event)
            observation=transport.try_read_observation()
            if observation is None: transport.wait_for_observation(2); continue
            if not transport.advertised:
                bootstrap_goal_runtime(runtime,transport,stop,sequence=sequence,initial_controls=controls)
                controls.clear(); sequence+=1; ticks+=1; continue
            requests=runtime.step(observation,controls); controls.clear(); ticks+=1
            if requests:
                try: transport.publish_action(requests,epoch=observation.epoch,tick=observation.server_tick,sequence=sequence)
                except __import__("sl_bots.runtime",fromlist=["QueueFull"]).QueueFull:
                    runtime.metrics["errors"]+=1
                sequence+=1
            runtime.check_decision_trace()
        runtime.close()  # Drain capture before writing a successful report.
        if trace:
            trace.close(); trace=None
        summary={"schema":"goal-runtime-report-v4","purpose":"test_only","package_sha256":package.sha256,
            "ticks":ticks,**{k:v for k,v in runtime.metrics.items() if k!="step_ns"}}
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(summary,sort_keys=True,allow_nan=False),encoding="utf-8")
        print(json.dumps(summary,sort_keys=True)); return 0
    finally:
        try:
            if transport: transport.close()
        finally:
            try:
                if runtime: runtime.close()
            finally:
                try:
                    if trace: trace.close()
                finally:
                    for s,handler in previous.items(): signal.signal(s,handler)


def bootstrap_goal_runtime(runtime,transport,stop,*,sequence=0,timeout_s=5.,initial_controls=()):
    deadline=time.monotonic()+timeout_s; controls=list(initial_controls)
    while not stop.is_set() and time.monotonic()<deadline:
        while (event:=transport.try_read_control()) is not None: controls.append(event)
        batch=transport.try_read_observation()
        if batch is None: transport.wait_for_observation(2); continue
        living={o.userid for o in batch.records if observation_is_alive(o)}
        if not living: continue
        requests=runtime.step(batch,controls,count_missing=False); controls.clear()
        if any(state.fallback for state in runtime.states.values()):
            raise RuntimeError("initial inference cannot produce valid current identity requests")
        if {r.userid for r in requests}==living:
            published=transport.publish_action(requests,epoch=batch.epoch,tick=batch.server_tick,sequence=sequence)
            runtime.check_decision_trace()
            if published is None: continue
            if transport.advertise_ready() is False: continue
            return batch
        runtime.check_decision_trace()
    raise RuntimeError("goal bootstrap timed out before control handoff")
