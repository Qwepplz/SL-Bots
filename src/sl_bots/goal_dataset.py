"""V4 legal observation datasets with original timing and complete-source splits."""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,math,re
from .goal_contracts import GoalObservationV2,IdentityV4,ContextValidV4,StageFlagsV4,encode_goal_observation,decode_goal_observation
from .observation_projection import ObservationMemory,project_observation
from .contracts import Phase
from .action_reconstruction import reconstruct_action,ACTION_MASK_FORWARD,ACTION_MASK_SIDE,ACTION_MASK_BUTTONS
from .goal_navigation import plan_route

def _json_bytes(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

@dataclass(frozen=True)
class GoalSampleV4:
    observation: GoalObservationV2
    context: dict
    candidates: tuple
    goal: dict
    route_features: dict
    action: dict
    masks: dict
    source_time: float
    duration_s: float
    identity: IdentityV4
    task_id: int
    source_tick: int
    install_tick: int
    execute_tick: int
    episode_id: str
    match_id: str
    source_sha256: str = ""
    control_source: str = ""
    override_mask: int = 0
    decision_source_tick: int | None = None
    decision_events: tuple | None = None

    @property
    def actor_input_bytes(self):
        # Labels and future reference states are excluded from decision inputs.
        return _json_bytes({"observation":encode_goal_observation(self.observation).hex(),
            "context":self.context,"candidates":self.candidates,"route_features":self.route_features})

def _movement_action(command,previous_buttons=0):
    forward,side=float(command.get("forward",0)),float(command.get("side",0))
    yaw=math.radians(float(command.get("yaw",0)))
    x=forward*math.cos(yaw)+side*math.sin(yaw); y=forward*math.sin(yaw)-side*math.cos(yaw)
    if not all(math.isfinite(v) for v in (x,y)): raise ValueError("nonfinite executed movement")
    move=0 if math.hypot(x,y)<25 else 1+math.floor((math.atan2(y,x)+math.pi/16)/(math.pi/8))%16
    buttons=int(command.get("buttons",0))
    stance=2 if buttons&4 else (1 if buttons&131072 else 0)
    jump=int(bool(buttons&2) and not bool(previous_buttons&2))
    return {"move":[move]*3,"stance":[stance]*3,"jump":[jump]*3,
            "executed":dict(command),"world_speed":math.hypot(x,y)}

def _observation_row(row):
    if isinstance(row.get("observation"),GoalObservationV2): return row["observation"]
    return decode_goal_observation(bytes.fromhex(row["observation_hex"]))

def _current_context(observation):
    import struct
    pos=tuple(float(x) for x in struct.unpack_from("<3h",observation.payload,14))
    result={"position":pos,"frozen":observation.payload[:4]==b"OBS1" and bool(observation.payload[42]&StageFlagsV4.FROZEN)}
    mask=ContextValidV4(observation.context_valid_mask)
    if mask&ContextValidV4.NAV: result["nav_area_id"]=observation.nav_area_id
    if mask&ContextValidV4.MONEY: result["money"]=observation.money
    if mask&ContextValidV4.INVENTORY: result["inventory_mask"]=observation.inventory_mask
    if mask&ContextValidV4.BOMB and observation.bomb_known_flags&2: result["bomb_position"]=observation.bomb_position
    if mask&ContextValidV4.VELOCITY: result["self_velocity_world"]=observation.self_velocity_world
    if mask&ContextValidV4.TASK: result.update(bridge_task_id=observation.task_id,bridge_task_status=observation.task_status)
    if mask&ContextValidV4.UTILITY: result.update(utility_stage=observation.utility_stage,utility_task_id=observation.task_id)
    result["requires_movement"]=not result["frozen"]
    return result

def _horizons(samples):
    output=[]
    for i,current in enumerate(samples):
        action={k:list(v) if isinstance(v,list) else v for k,v in current.action.items()}
        masks={k:list(v) if isinstance(v,list) else v for k,v in current.masks.items()}
        for h,offset in enumerate((0.125,0.250),1):
            target=None
            previous=current
            for candidate in samples[i+1:]:
                if candidate.source_tick!=previous.execute_tick: break
                previous=candidate
                if candidate.identity!=current.identity or candidate.episode_id!=current.episode_id: break
                if candidate.source_time>=current.source_time+offset-1e-9:
                    if candidate.source_time<=current.source_time+offset+candidate.duration_s/2: target=candidate
                    break
            if target and (current.masks["move"][0] or current.masks["jump"][0]):
                for key in ("move","stance","jump"):
                    action[key][h]=target.action[key][0]; masks[key][h]=target.masks[key][0]
            else:
                for key in ("move","stance","jump"): masks[key][h]=False
        masks["actor"]=[v and not current.override_mask for key in ("move","stance","jump") for v in masks[key]]
        output.append(replace(current,action=action,masks=masks))
    return tuple(output)

def validate_decision_events(events,identity,tick):
    if events is None: return None
    from .goal_contracts import DecisionIntentV4
    if not isinstance(events,(list,tuple)): raise ValueError("decision trace events must be a list")
    events=json.loads(_json_bytes(events))  # Normalize live IntEnums and detach captured metadata.
    phases={"before_decision":0,"after_decision":1,"after_movement":2}; previous=(-1,-1)
    fields=set(asdict(DecisionIntentV4()))
    for event in events:
        if not isinstance(event,dict): raise ValueError("invalid decision trace event")
        integers=("epoch","userid","life_id","generation","revision","source_tick","accepted_tick",
                  "input_task_id","input_installed_tick","task_id")
        if any(type(event.get(k)) is not int or event[k]<0 for k in integers):
            raise ValueError("invalid decision trace identity or Tick")
        if tuple(event[k] for k in ("epoch","userid","life_id"))!=(identity.epoch,identity.userid,identity.life_id):
            raise ValueError("decision trace identity mismatch")
        source=event["source_tick"]; phase=phases.get(event.get("phase"))
        prior=event.get("previous_source_tick")
        if "previous_source_tick" not in event or (prior is not None and (type(prior) is not int or not 0<=prior<source)):
            raise ValueError("invalid decision trace previous acceptance source")
        if (event["accepted_tick"]!=tick or not event["input_installed_tick"]<=source<=tick or tick-source>128
            or phase is None or (phase==0 and source==tick) or min(event["input_task_id"],event["task_id"])<1):
            raise ValueError("invalid decision trace acceptance phase or Tick")
        if phase<previous[0] or source<=previous[1]: raise ValueError("decision trace order is inconsistent")
        previous=(phase,source)
        for name in ("intent","input_intent","installed_intent"):
            intent=event.get(name)
            if not isinstance(intent,dict) or set(intent)!=fields: raise ValueError("decision trace requires complete intent")
            if (type(intent["command"]) is not int or not 0<=intent["command"]<=2 or
                type(intent["task"]) is not int or not 0<=intent["task"]<6 or
                intent["engagement"] not in {"hold_fire","visible_enemy"} or
                any(type(intent[k]) is not bool for k in ("silent","reload")) or
                any(intent[k] is not None and not isinstance(intent[k],str) for k in ("goal_key","via_anchor_key","look_anchor_key")) or
                any(type(intent[k]) is not int or intent[k]<-1 for k in ("weapon_select","buy_action")) or
                type(intent["operation_id"]) is not int or intent["operation_id"]<0):
                raise ValueError("invalid decision trace intent")
    return tuple(events)


def read_goal_decision_trace(path):
    result={}
    for line in Path(path).read_bytes().splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        if row.get("schema")!="goal-decision-trace-v4" or row.get("purpose")!="test_only":
            raise ValueError("decision trace schema/purpose mismatch")
        if any(type(row.get(k)) is not int or row[k]<0 for k in ("epoch","userid","life_id","source_tick","generation")):
            raise ValueError("invalid decision trace row identity/Tick")
        identity=IdentityV4(row["epoch"],row["userid"],row["life_id"])
        key=(identity.epoch,identity.userid,identity.life_id,row["source_tick"])
        if key in result: raise ValueError("duplicate decision trace identity/Tick")
        events=validate_decision_events(row.get("events"),identity,row["source_tick"])
        if events is None or any(e["generation"]!=row["generation"] for e in events):
            raise ValueError("decision trace generation or event evidence is missing")
        result[key]=events
    return result


def align_teacher_commands(observations,commands) -> tuple[GoalSampleV4,...]:
    indexed={}; seen=set(); rosters={}
    for row in observations:
        observation=_observation_row(row)
        key=(int(row["epoch"]),observation.userid,observation.life_id,int(row["round"]),int(row["source_tick"]))
        if key in indexed: raise ValueError("duplicate observation identity/Tick")
        indexed[key]=(row,observation)
        rosters.setdefault((key[0],key[3],key[4]),[]).append(observation)
    samples=[]; previous={}
    for command in commands:
        if command.get("paused",False): continue
        executed_valid=command.get("executed") is True
        source=int(command["source_tick"]); executed=int(command["execute_tick"]); installed=int(command["install_tick"])
        if executed!=source+1 or installed!=executed: continue
        key=(int(command["epoch"]),int(command["userid"]),int(command["life_id"]),int(command["round"]),source)
        found=indexed.get(key)
        if not found: continue
        if key in seen: raise ValueError("duplicate executed command identity/Tick")
        seen.add(key); row,observation=found
        duration=float(command["duration_s"])
        if not math.isfinite(duration) or abs(duration-1/128)>1e-8: raise ValueError("live teacher requires real 128Tick duration")
        actor_key=key[:4]; prior_tick,prior_buttons=previous.get(actor_key,(-2,0))
        action=_movement_action(command["action"] if executed_valid else {},
            prior_buttons if prior_tick==source-1 else 0)
        previous[actor_key]=(source,int(action["executed"].get("buttons",0)))
        override=int(command.get("override_mask",0))
        decision_events=validate_decision_events(command.get("decision_events"),IdentityV4(*key[:3]),source)
        decision_source=command.get("decision_source_tick")
        if decision_source is not None:
            decision_source=int(decision_source)
            if not 0<=decision_source<=source: raise ValueError("invalid recorded decision source Tick")
        masks={"move":[executed_valid,False,False],"stance":[executed_valid and action["move"][0]!=0,False,False],
               "jump":[executed_valid,False,False],"actor":[executed_valid and not override]*3,
               "decision":executed_valid and bool(command.get("decision_labels_valid",False))}
        context=_current_context(observation)
        if row.get("current_intent") is not None: context["current_intent"]=dict(row["current_intent"])
        if (observation.context_valid_mask&ContextValidV4.TASK and observation.task_id
            and not context.get("current_intent") and not decision_events):
            masks["decision"]=False
        context["teammates"]={o.userid:{"alive":True,"nav_area_id":o.nav_area_id if o.context_valid_mask&ContextValidV4.NAV else None,
            "position":_current_context(o)["position"]} for o in rosters[(key[0],key[3],key[4])]
            if o.userid!=observation.userid
            and o.payload[6]==observation.payload[6] and o.payload[10]>0}
        samples.append(GoalSampleV4(observation,context,tuple(row.get("candidates",())),
            dict(command.get("goal_label",{})),dict(row.get("route_features",{})),action,masks,
            float(row["source_time"]),duration,IdentityV4(key[0],key[1],key[2]),int(command["task_id"]),
            source,installed,executed,str(row["episode_id"]),str(row["match_id"]),
            str(row.get("source_sha256","")),str(command["control_source"]),override,decision_source,decision_events))
    return _horizons(sorted(samples,key=lambda s:(s.episode_id,s.identity.userid,s.source_time)))

def project_raw_goal_sequence(ticks,observer_id,*,match_sha256,episode_id,graph=None):
    memory=ObservationMemory(phase=Phase.LIVE); samples=[]; previous_buttons=0
    for i,current in enumerate(ticks[:-1]):
        following=ticks[i+1]
        own=next((p for p in current.players if str(p.get("entity_id"))==str(observer_id)),None)
        future=next((p for p in following.players if str(p.get("entity_id"))==str(observer_id)),None)
        if not own or not future: continue
        boundary=any(own.get(k)!=future.get(k) for k in ("userid","life_id","round","round_number"))
        if boundary or not own.get("is_alive",own.get("health",0)>0) or own.get("paused",False):
            memory=ObservationMemory(phase=Phase.LIVE); previous_buttons=0; continue
        duration=following.demo_time_s-current.demo_time_s
        if not math.isfinite(duration) or duration<=0: raise ValueError("monotonic original Demo time required")
        label=reconstruct_action(current,current,following,observer_id=observer_id)
        projected=project_observation(current,observer_id,memory)
        pos=tuple(own.get("position",(0,0,0))); area=int(own.get("area_id",0) or 0)
        uid=int(own.get("userid",observer_id)); life=int(own.get("life_id",1))
        obs=GoalObservationV2(payload=projected.payload,userid=uid,life_id=life,
            context_valid_mask=int(ContextValidV4.VELOCITY)|(int(ContextValidV4.NAV) if area else 0),
            nav_area_id=area,self_velocity_world=tuple(own.get("velocity",(0,0,0))))
        command={"forward":label.forward*250,"side":label.side*250,"yaw":float(own.get("view_yaw_deg",0)),
                 "buttons":label.buttons}
        action=_movement_action(command,previous_buttons); previous_buttons=label.buttons
        known_move=bool(label.loss_mask&ACTION_MASK_FORWARD and label.loss_mask&ACTION_MASK_SIDE and following.server_tick==current.server_tick+1)
        known_buttons=bool(label.loss_mask&ACTION_MASK_BUTTONS)
        masks={"move":[known_move,False,False],"stance":[known_move and known_buttons and action["move"][0]!=0,False,False],
               "jump":[known_buttons,False,False],"actor":[],"decision":False}
        goal={}; routes={}; candidates=()
        if graph:
            nearest=min(graph.anchors.values(),key=lambda a:math.dist(a.position,tuple(future.get("position",pos))))
            # The future own position chooses a static legal label; path uses current state.
            goal={"task":0,"goal_key":nearest.key,"area_id":nearest.area_id,"label_valid":True}
            route=plan_route(graph,area,nearest.key,None,frozenset())
            routes={"waypoints":route.waypoints,"goal_position":route.goal_position,"area_ids":route.area_ids,
                    "reachable":route.status=="running" and not route.failed}
            candidates=tuple({"key":a.key,"area_id":a.area_id,"position":a.position} for a in graph.anchors.values())
        samples.append(GoalSampleV4(obs,_current_context(obs),candidates,goal,routes,action,masks,current.demo_time_s,duration,
            IdentityV4(1,uid,life),0,current.server_tick,following.server_tick,following.server_tick,
            f"{episode_id}/r{own.get('round_number',own.get('round',0))}/u{uid}/l{life}",
            match_sha256,match_sha256,"demo_reconstruction",0))
    return _horizons(samples)

@dataclass(frozen=True)
class DatasetManifestV4:
    path: str
    sha256: str
    sources_sha256: str
    splits: dict
    statistics: dict
    read_audit: tuple
    coverage: dict

def _sample_json(sample):
    row=asdict(sample); row["observation"]=encode_goal_observation(sample.observation).hex()
    row["identity"]=asdict(sample.identity); return row

def write_goal_rollout(episode,root:Path) -> Path:
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    episode=tuple(episode)
    if not episode: raise ValueError("cannot write empty episode")
    key=hashlib.sha256(episode[0].episode_id.encode()).hexdigest()[:24]
    path=root/(key+".jsonl")
    if path.exists(): raise ValueError("episode output already exists")
    path.write_bytes(b"".join(_json_bytes(_sample_json(sample))+b"\n" for sample in episode))
    return path

def read_goal_raw_window(path:Path,*,start_row:int,max_ticks:int):
    from .demo_pipeline import RawTickV1,_arrow
    if type(start_row) is not int or start_row<0 or type(max_ticks) is not int or max_ticks<=0:
        raise ValueError("explicit nonnegative row and positive window required")
    pa=_arrow(); ticks=[]; skip=start_row
    with pa.memory_map(str(path),"r") as source:
        reader=pa.ipc.open_file(source); meta=reader.schema.metadata or {}
        if any(meta.get(k)!=v for k,v in {b"schema":b"RawTickV1",b"purpose":b"test_only",b"map_name":b"de_mirage"}.items()):
            raise ValueError("raw schema/purpose/map mismatch")
        for index in range(reader.num_record_batches):
            batch=reader.get_batch(index)
            if skip>=batch.num_rows:
                skip-=batch.num_rows; continue
            rows=batch.slice(skip,min(max_ticks-len(ticks),batch.num_rows-skip)).to_pylist(); skip=0
            ticks.extend(RawTickV1(r["server_tick"],r["demo_time_s"],r["delta_time_s"],
                         tuple(json.loads(r["players_json"])),tuple(json.loads(r["events_json"]))) for r in rows)
            if len(ticks)>=max_ticks: break
    return tuple(ticks)


def build_goal_dataset(source_manifest:Path,config) -> DatasetManifestV4:
    if config.purpose!="test_only": raise ValueError("V4 datasets remain test_only")
    source_manifest=Path(source_manifest); source_blob=source_manifest.read_bytes(); raw=json.loads(source_blob)
    if raw.get("schema")!="goal-source-manifest-v4" or raw.get("purpose")!="test_only": raise ValueError("source manifest schema/purpose mismatch")
    graph=None
    if raw.get("nav_graph"):
        from .goal_navigation import load_nav_graph
        graph=load_nav_graph(Path(raw["nav_graph"]["path"]),raw["nav_graph"]["sha256"])
    entries=raw["sources"]; hashes={}; match_ids={}; episodes=set()
    for entry in entries:
        split=entry["split"]; match_hash=entry["match_sha256"]; match_id=entry["match_id"]; episode=entry["episode_id"]
        if split not in {"train","validation","test"} or not re.fullmatch("[0-9a-f]{64}",match_hash):
            raise ValueError("complete match SHA/split required")
        if episode in episodes: raise ValueError("duplicate or overlapping episode")
        episodes.add(episode)
        if match_hash in hashes and hashes[match_hash]!=(split,match_id): raise ValueError("source match occurs in multiple splits or aliases")
        if match_id in match_ids and match_ids[match_id]!=(match_hash,split): raise ValueError("match identity is inconsistent")
        hashes[match_hash]=(split,match_id); match_ids[match_id]=(match_hash,split)
    output=Path(config.data_root)/"datasets"/hashlib.sha256(source_blob).hexdigest()[:20]
    output.mkdir(parents=True,exist_ok=True)
    splits={name:{"status":"withheld" if name=="test" else "ready","files":[],"samples":0} for name in ("train","validation","test")}
    audit=[]; train_samples=[]; coverage={"movement":0,"decision":0,"utility":0,"raw_reprojected":0}
    for entry in entries:
        split=entry["split"]
        if split=="test": continue
        path=Path(entry["path"])
        with path.open("rb") as stream: digest=hashlib.file_digest(stream,"sha256").hexdigest()
        data=path.read_bytes() if entry["format"]=="teacher-v4-jsonl" else b""
        if digest!=entry["sha256"]: raise ValueError("source file hash mismatch")
        audit.append({"path":str(path),"sha256":digest,"split":split,"purpose":"projection"})
        decision_trace=None
        if entry.get("decision_trace") is not None:
            if entry["format"]!="teacher-v4-csv": raise ValueError("decision trace appendix requires teacher CSV")
            trace_entry=entry["decision_trace"]; trace_path=Path(trace_entry["path"])
            with trace_path.open("rb") as stream: trace_sha=hashlib.file_digest(stream,"sha256").hexdigest()
            if trace_sha!=trace_entry["sha256"]: raise ValueError("decision trace file hash mismatch")
            audit.append({"path":str(trace_path),"sha256":trace_sha,"split":split,"purpose":"decision_acceptance"})
            decision_trace=read_goal_decision_trace(trace_path)
        if entry["format"]=="teacher-v4-jsonl":
            rows=[json.loads(line) for line in data.splitlines() if line.strip()]
            if any(r.get("schema")!="goal-capture-v4" or r.get("purpose")!="test_only" for r in rows): raise ValueError("teacher schema/purpose mismatch")
            samples=align_teacher_commands([r["observation"] for r in rows],[r["command"] for r in rows])
        elif entry["format"]=="teacher-v4-csv":
            samples=read_goal_teacher_csv(path,match_id=entry["match_id"],match_sha256=entry["match_sha256"],
                graph=graph,decision_trace=decision_trace)
        elif entry["format"]=="raw-arrow-v1":
            ticks=read_goal_raw_window(path,start_row=entry.get("start_row",0),max_ticks=entry["max_ticks"])
            samples=project_raw_goal_sequence(ticks,entry["observer_id"],match_sha256=entry["match_sha256"],episode_id=entry["episode_id"],graph=graph)
            coverage["raw_reprojected"]+=len(samples)
        else: raise ValueError("old sequence shards must be reprojected from raw input")
        samples=tuple(replace(s,episode_id=entry["episode_id"]+"/"+s.episode_id,
            match_id=entry["match_id"],source_sha256=digest) for s in samples)
        partitions={}
        for sample in samples: partitions.setdefault(sample.episode_id,[]).append(sample)
        for episode_id,episode_samples in partitions.items():
            target=write_goal_rollout(episode_samples,output/split)
            splits[split]["files"].append({"path":str(target),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                "source_sha256":digest,"episode_id":episode_id,"match_sha256":entry["match_sha256"]})
            splits[split]["samples"]+=len(episode_samples)
        if split=="train": train_samples.extend(samples)
        coverage["movement"]+=sum(any(s.masks["move"]) for s in samples)
        coverage["decision"]+=sum(s.masks["decision"] for s in samples)
    fit_samples=[s for s in train_samples if s.masks["move"][0]]
    statistics={"mean_executed_speed":sum(s.action["world_speed"] for s in fit_samples)/max(len(fit_samples),1),
                "mean_duration_s":sum(s.duration_s for s in fit_samples)/max(len(fit_samples),1),
                "fit_split":"train","fit_samples":len(fit_samples)}
    payload={"schema":"goal-dataset-v4","purpose":"test_only","sources_sha256":hashlib.sha256(source_blob).hexdigest(),
             "splits":splits,"statistics":statistics,"read_audit":audit,"coverage":coverage,
             "nav_graph_sha256":graph.sha256 if graph else None}
    blob=_json_bytes(payload); manifest_path=output/"manifest.json"; manifest_path.write_bytes(blob)
    return DatasetManifestV4(str(manifest_path),hashlib.sha256(blob).hexdigest(),payload["sources_sha256"],
                             splits,statistics,tuple(audit),coverage)

def load_goal_samples(manifest,split,*,purpose="fit"):
    if split not in {"train","validation","test"} or purpose not in {"fit","evaluate"}: raise ValueError("invalid dataset access purpose")
    if split=="test" and purpose=="fit": raise ValueError("withheld test cannot fit statistics or weights")
    if manifest.splits[split]["status"]=="withheld": raise ValueError("test projection requires a frozen evaluation run")
    samples=[]
    for item in manifest.splits[split]["files"]:
        blob=Path(item["path"]).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=item["sha256"]: raise ValueError("derived episode hash mismatch")
        for line in blob.splitlines():
            row=json.loads(line); row["observation"]=decode_goal_observation(bytes.fromhex(row["observation"]))
            row["identity"]=IdentityV4(**row["identity"]); row["candidates"]=tuple(row["candidates"])
            row["decision_events"]=validate_decision_events(row.get("decision_events"),row["identity"],row["source_tick"])
            samples.append(GoalSampleV4(**row))
    return tuple(samples)

def build_goal_data_cli(args,cfg):
    if args.manifest is None: raise ValueError("--manifest is required for explicit train/validation sources")
    if args.dry_run:
        print(json.dumps({"purpose":"test_only","operation":"build-data","manifest":str(args.manifest)})); return 0
    result=build_goal_dataset(args.manifest,cfg)
    print(json.dumps(asdict(result),sort_keys=True)); return 0

def read_goal_teacher_csv(path,*,match_id,match_sha256,graph=None,decision_trace=None):
    import csv
    from .goal_contracts import decode_goal_request,TaskKindV4,GoalKindV4,RequestValidV4,RequestFlagsV4
    observations=[]; commands=[]; intents={}
    with Path(path).open(encoding="utf-8",newline="") as stream:
        for raw in csv.DictReader(stream):
            source=int(raw["source_tick"]); tick=int(raw["execute_tick"]); uid=int(raw["userid"]); life=int(raw["life_id"])
            epoch=int(raw["epoch"]); round_number=int(raw["round"]); control=int(raw["control_source"])
            observation=decode_goal_observation(bytes.fromhex(raw["observation_hex"]))
            events=None
            if decision_trace is not None:
                key=(epoch,uid,life,source)
                if key not in decision_trace or (observation.userid,observation.life_id)!=(uid,life):
                    raise ValueError("decision trace is missing an observation identity/Tick")
                events=decision_trace[key]
            episode=f"{match_id}/r{round_number}/u{uid}/l{life}/e{epoch}"
            observations.append({"observation":observation,"epoch":epoch,"round":round_number,"source_tick":source,
                "source_time":source/128,"episode_id":episode,"match_id":match_id,"source_sha256":match_sha256})
            labels={}; labels_valid=False; decision_source=None
            request_hex=raw.get("execution_request_hex","")
            if control==1 and request_hex and any(bytes.fromhex(request_hex)):
                request=decode_goal_request(bytes.fromhex(request_hex))
                if (request.userid,request.life_id,request.source_tick,request.target_tick)!=(uid,life,source,tick):
                    raise ValueError("recorded request does not belong to actual command")
                if request.valid_mask&RequestValidV4.TASK:
                    decision_source=request.decision_source_tick
                    if raw.get("decision_source_tick") not in (None,"") and int(raw["decision_source_tick"])!=decision_source:
                        raise ValueError("recorded decision source disagrees with actual request")
                if (graph and request.valid_mask&RequestValidV4.TASK and tick==source+1
                    and int(raw["install_tick"])==tick and (observation.userid,observation.life_id)==(uid,life)):
                    if request.task_kind==TaskKindV4.HOLD and request.goal_id==-1:
                        labels={"task":int(TaskKindV4.HOLD),"goal_key":None}
                    elif request.task_kind in (TaskKindV4.MOVE,TaskKindV4.HOLD):
                        anchor=next((a for a in graph.anchors.values() if a.area_id==request.goal_id),None)
                        if anchor: labels={"task":int(request.task_kind),"goal_key":anchor.key}
                    elif request.goal_kind==GoalKindV4.TEAMMATE: labels={"task":int(request.task_kind),"goal_key":f"teammate:{request.goal_id}"}
                    elif request.goal_kind==GoalKindV4.UTILITY: labels={"task":int(request.task_kind),"goal_key":f"utility:{request.utility_id}"}
                    elif request.goal_kind==GoalKindV4.BOMBSITE: labels={"task":int(request.task_kind),"goal_key":f"bombsite:{request.goal_id}"}
                    elif request.goal_kind==GoalKindV4.BOMB: labels={"task":int(request.task_kind),"goal_key":"bomb:0"}
                    labels_valid=bool(labels)
                    if labels_valid:
                        labels["silent"]=int(bool(request.flags&RequestFlagsV4.SILENT))
                        if request.flags&(RequestFlagsV4.HOLD_FIRE|RequestFlagsV4.VISIBLE_ENEMY):
                            labels["engagement"]=int(bool(request.flags&RequestFlagsV4.VISIBLE_ENEMY))
                        if request.valid_mask&RequestValidV4.WEAPON: labels["weapon"]=request.weapon_select+1
                        if request.valid_mask&RequestValidV4.BUY: labels["buy"]=request.buy_action
                        if request.valid_mask&RequestValidV4.OPERATION: labels["reload"]=int(bool(request.flags&RequestFlagsV4.RELOAD))
                        actor=(epoch,uid,life,round_number)
                        previous=intents.get((actor,observation.task_id))
                        previous=previous[1] if previous and previous[0]<source else None
                        if observation.context_valid_mask&ContextValidV4.TASK:
                            labels["command"]=int(request.task_id!=observation.task_id)
                            if request.task_id==observation.task_id and previous is None: previous=labels
                            labels_valid=not observation.task_id or previous is not None
                        if previous: observations[-1]["current_intent"]=dict(previous)
                        intents[(actor,request.task_id)]=(source,dict(labels))
            commands.append({"epoch":epoch,"round":round_number,"userid":uid,"life_id":life,"source_tick":source,
                "install_tick":int(raw["install_tick"]),"execute_tick":tick,"task_id":int(raw["task_id"]),
                "duration_s":float(raw["duration_s"]),"control_source":{1:"sl_bots_bridge",2:"engine",3:"bridge_guard"}.get(control,"unknown"),
                "executed":control in (1,2),"override_mask":int(raw["override_mask"]),
                "goal_label":labels,"decision_labels_valid":labels_valid or (control==1 and bool(events)),
                "decision_source_tick":decision_source,"decision_events":events,
                "action":{k:float(raw[k]) for k in ("forward","side","up","yaw","pitch")}|
                         {"buttons":int(raw["buttons"]),"weapon":int(raw["weapon"])}})
    return align_teacher_commands(observations,commands)
