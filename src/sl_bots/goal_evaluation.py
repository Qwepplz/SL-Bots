"""Frozen test-only baselines and evidence-bound goal gates."""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,math,random
import numpy as np
from .lineage import require_test_only
from .goal_contracts import DecisionIntentV4,TaskCommandV4,TaskKindV4,TaskStatusV4
from .goal_runtime import MovementPredictionV4,DecisionResultV4

class NavTeacherPolicyV4:
    def __init__(self,*,purpose):
        require_test_only(purpose)
    def infer(self,frames):
        result={}
        for frame in frames:
            route=frame.controller.route; move=stance=jump=0
            if route and route.waypoints and frame.feedback.status not in {
                TaskStatusV4.ARRIVED,TaskStatusV4.FAILED,TaskStatusV4.CANCELLED}:
                position=frame.context["position"]; index=0
                while index+1<len(route.waypoints) and math.dist(position,route.waypoints[index])<=24: index+=1
                target=route.waypoints[index]; dx,dy=target[0]-position[0],target[1]-position[1]
                if math.hypot(dx,dy)>1.:
                    move=1+int(math.floor((math.atan2(dy,dx)%math.tau)/(math.tau/16)+.5))%16
                offset=route.waypoint_offset+index
                constraint=route.constraints[offset] if offset<len(route.constraints) else "walk"
                stance=2 if constraint=="crouch" else int(frame.controller.intent.silent)
                jump=int(constraint=="jump" and math.hypot(dx,dy)<=96)
            result[frame.userid]=MovementPredictionV4((move,)*3,(stance,)*3,(jump,)*3)
        return result

class FixedTaskScriptV4:
    def __init__(self,graph,*,purpose,goals=None):
        require_test_only(purpose); self.graph=graph; self.goals=dict(goals or {})
    def infer(self,frames):
        result={}
        for frame in frames:
            target=self.goals.get(frame.userid)
            if target is None:
                observation=frame.observation; team=observation.payload[6]
                if team==3 and observation.bomb_known_flags&3==3:
                    target=DecisionIntentV4(TaskCommandV4.REPLACE,TaskKindV4.DEFUSE,"bomb:0",engagement="visible_enemy")
                else:
                    sites=[a for a in self.graph.anchors.values() if a.place in {"BombsiteA","BombsiteB"} and self.graph.areas[a.area_id].standable]
                    areas=sites or [a for a in self.graph.anchors.values() if self.graph.areas[a.area_id].standable]
                    anchor=areas[frame.userid%len(areas)] if areas else None
                    kind=TaskKindV4.PLANT if team==2 and observation.bomb_known_flags&4 and sites else TaskKindV4.MOVE
                    key=("bombsite:"+str(anchor.area_id) if kind==TaskKindV4.PLANT else anchor.key) if anchor else None
                    target=DecisionIntentV4(TaskCommandV4.REPLACE,kind if key else TaskKindV4.HOLD,key,engagement="visible_enemy")
            if target.goal_key==frame.controller.goal_key and target.task==frame.controller.kind:
                target=replace(target,command=TaskCommandV4.KEEP)
            result[frame.userid]=DecisionResultV4(target,None)
        return result


def _has_corner(points):
    for a,b,c in zip(points,points[1:],points[2:]):
        incoming=(b[0]-a[0],b[1]-a[1]); outgoing=(c[0]-b[0],c[1]-b[1])
        length=math.hypot(*incoming)*math.hypot(*outgoing)
        if length>1. and sum(x*y for x,y in zip(incoming,outgoing))/length<=math.cos(math.pi/4):
            return True
    return False


def _generate_goal_scenarios(graph,seed,split,excluded):
    from .goal_navigation import plan_route
    rng=random.Random(seed+(100000 if split=="test" else 200000))
    anchors=sorted(k for k,a in graph.anchors.items() if graph.areas[a.area_id].standable); scenarios=[]; used=set()
    excluded_pairs={tuple(pair[:2]) for pair in excluded}
    slices=("ordinary_short","ordinary_long","ordinary_height","ordinary_corner",
        "ordinary_narrow","ordinary_silent","recovery_dynamic","recovery_switch")
    for category in slices:
        selected=0
        for _ in range(30000):
            start_key,goal_key=rng.sample(anchors,2)
            start,goal=graph.anchors[start_key],graph.anchors[goal_key]
            signature=(start_key,goal_key,category)
            if signature in used or (start_key,goal_key) in excluded_pairs: continue
            distance=math.dist(start.position,goal.position)
            if category=="ordinary_short" and not 64<=distance<=512: continue
            if category=="ordinary_long" and distance<1024: continue
            if category=="ordinary_height" and abs(start.position[2]-goal.position[2])<48: continue
            route=plan_route(graph,start.area_id,goal_key,None,frozenset())
            if route.status!="running": continue
            if category=="ordinary_corner" and not _has_corner((start.position,*route.navigation_points,goal.position)): continue
            if category=="ordinary_narrow" and not any(w<=64 for w in route.portal_widths): continue
            used.add(signature); selected+=1
            scenario_id=hashlib.sha256(json.dumps([seed,split,*signature]).encode()).hexdigest()[:24]
            scenarios.append({"id":scenario_id,"seed":seed,"slice":category,"start":start.position,"start_key":start_key,
                "start_area_id":start.area_id,"goal":goal.position,"goal_area_id":goal.area_id,"goal_key":goal_key,
                "silent":category=="ordinary_silent","dynamic_blocker":category=="recovery_dynamic",
                "goal_switch":category=="recovery_switch","timeout_ticks":max(1280,int(distance/100*128+1280)),
                "start_tolerance":{"xy":32.,"z":18.},"success_tolerance":{"xy":32.,"z":18.}})
            if selected==25: break
        if selected<25: raise ValueError("insufficient registered diversity for "+category)
    return scenarios

def freeze_goal_suite(config,map_catalog,baseline_hashes,output: Path):
    from .goal_navigation import build_anchor_catalog
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError("frozen gate manifests are immutable")
    require_test_only(config.purpose)
    if map_catalog.get("nav_provenance")!="live-nav-provider" or map_catalog.get("core_connectivity_verified") is not True:
        raise ValueError("verified live provider/core connectivity required before freezing")
    _validate_gate_thresholds(config.raw["gates"])
    graph=map_catalog["graph"]; anchors=build_anchor_catalog(graph)
    coverage=anchors.coverage
    if (coverage["discarded_anchors"]!=0 or coverage["covered_anchors"]!=coverage["total_anchors"] or
        coverage["covered_anchors"]!=len(graph.areas) or not 0<coverage["region_count"]<=63 or coverage["max_local"]>63):
        raise ValueError("complete core catalog coverage required")
    for key in ("nav_teacher","fixed_tasks"):
        if not _hash(baseline_hashes.get(key)): raise ValueError("baseline full hash required")
    prior=baseline_hashes.get("previous_candidate")
    if prior is not None and not _hash(prior): raise ValueError("previous candidate full hash required")
    utility=map_catalog["utility_catalog"]
    if utility.bsp_sha256!=graph.bsp_sha256 or utility.nav_sha256!=graph.nav_sha256:
        raise ValueError("utility/navigation lineage mismatch")
    split=map_catalog.get("scenario_split","test")
    if split not in {"test","validation"}: raise ValueError("independent validation/test scenario split required")
    scenarios=[]
    for seed in (7,17,29):
        scenarios.extend(_generate_goal_scenarios(graph,seed,split,map_catalog.get("excluded_pairs",())))
    value={"schema":"goal-gate-manifest-v4","purpose":"test_only","source":"frozen-live-scenarios-v4",
        "scenario_split":split,"seeds":[7,17,29],"thresholds":dict(config.raw["gates"]),
        "config_sha256":hashlib.sha256(json.dumps(config.raw,sort_keys=True).encode()).hexdigest(),
        "config_digest_format":"canonical-json-raw","baseline_hashes":dict(baseline_hashes),
        "map":{"name":"de_mirage","bsp_sha256":graph.bsp_sha256,"nav_sha256":graph.nav_sha256,"graph_sha256":graph.sha256},
        "anchors_sha256":anchors.sha256,"utility_catalog_sha256":utility.sha256,
        "scenarios":scenarios,"utility_actions":[a.id for a in utility.actions.values() if a.available],
        "bootstrap":{"unit":"complete_match","resamples":10000,"confidence":.95},
        "episode_boundary":"current epoch/userid/life, verified start, task install to arrival/failure/timeout",
        "invalid_timeout":"reachable legal goal plus verified sustained no progress; otherwise unknown",
        "review_focus_tests":{"1":["test_goal_contracts","test_goal_runtime","test_goal_export"],
            "2":["test_goal_tasks","test_goal_runtime"],"3":["botmimic_control_contract","test_goal_tasks"],
            "4":["test_training_goal"],"5":["test_goal_navigation","test_goal_dataset","test_goal_evaluation"]}}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream: json.dump(value,stream,sort_keys=True,allow_nan=False)
    return value

def _hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class GoalGateReportV4:
    status: str
    suite: str
    frozen_sha256: str
    seed_reports: dict
    reasons: tuple
    qualified: bool = False
    purpose: str = "test_only"
    schema: str = "goal-control-gate-v4"

def _nonfinite(value):
    if isinstance(value,float): return not math.isfinite(value)
    if isinstance(value,dict): return any(_nonfinite(v) for v in value.values())
    if isinstance(value,(list,tuple)): return any(_nonfinite(v) for v in value)
    return False

class _Verdict:
    def __init__(self): self.failed=[]; self.missing=[]
    def fail(self,reason): self.failed.append(reason)
    def lack(self,reason): self.missing.append(reason)
    @property
    def status(self): return "failed" if self.failed else "indeterminate" if self.missing else "passed"
    @property
    def reasons(self): return tuple(self.failed+self.missing)

def evaluate_utility_trials_v4(trials):
    verdict=_Verdict(); eligible=[]; seen=set()
    for trial in trials:
        if trial.get("within_tolerance") is False and trial.get("accepted") is True:
            verdict.fail("out-of-tolerance action accepted")
        identity=tuple(trial.get(k) for k in ("epoch","userid","life_id","source_tick"))
        if any(type(v)!=int or v<0 for v in identity):
            verdict.lack("trial identity missing"); continue
        if identity in seen: verdict.fail("duplicate trial identity")
        seen.add(identity)
        if trial.get("within_tolerance") is not True: continue
        eligible.append(trial)
    if len(eligible)<100: verdict.lack("at least 100 tolerance-qualified trials required")
    rate=sum(t.get("legal_released") is True and t.get("effect_observed") is True for t in eligible)/max(1,len(eligible))
    if len(eligible)>=100 and rate<.95: verdict.fail("joint legal release/effect success below .95")
    return {"status":verdict.status,"count":len(eligible),"joint_success_rate":rate,"reasons":verdict.reasons}

def bootstrap_goal_matches_v4(pairs,*,seed,resamples=10000,confidence=.95):
    if len(pairs)<30 or resamples<1000 or confidence!=.95: raise ValueError("complete-match confidence evidence required")
    ids=[p["match_id"] for p in pairs]
    if len(set(ids))!=len(ids) or any(p.get("complete_mr12") is not True for p in pairs):
        raise ValueError("unique complete MR12 pairs required")
    values=np.asarray([p["candidate_outcome"]-p["baseline_outcome"] for p in pairs],dtype=np.float64)
    if not np.isfinite(values).all() or any(p[k] not in (0.,.5,1.) for p in pairs for k in ("candidate_outcome","baseline_outcome")):
        raise ValueError("finite complete-match outcomes required")
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(pairs),size=(resamples,len(pairs)))
    estimate=values[draws].mean(1); alpha=(1-confidence)/2
    return {"unit":"complete_match","count":len(pairs),"mean_delta":float(values.mean()),
        "confidence":confidence,"resamples":resamples,"ci":list(map(float,np.quantile(estimate,[alpha,1-alpha])))}

def _movement_gate(report,frozen,seed,verdict):
    raw=report.get("movement",{}).get("episodes",[])
    expected={s["id"]:s for s in frozen["scenarios"] if s["seed"]==seed}
    if len(raw)<frozen["thresholds"]["movement_episodes_per_seed"]: verdict.lack("movement sample count")
    seen=set(); slices={}
    for episode in raw:
        complete=True
        for field in ("teleports","invalid_positions"):
            if type(episode.get(field))!=int: verdict.lack("missing "+field); complete=False
            elif episode[field]: verdict.fail("nonzero "+field)
        key=episode.get("scenario_id")
        if key in seen: verdict.fail("duplicate movement scenario"); continue
        seen.add(key)
        if key not in expected: verdict.fail("unregistered movement scenario"); continue
        scenario=expected[key]; category=scenario["slice"]
        identity=episode.get("identity")
        if not isinstance(identity,(list,tuple)) or len(identity)!=3 or any(type(x)!=int or x<=0 for x in identity):
            verdict.lack("movement epoch/userid/life missing"); complete=False
        if episode.get("source_time_verified") is not True:
            (verdict.lack if "source_time_verified" not in episode else verdict.fail)("movement source time unverified"); complete=False
        start,end=episode.get("start_tick"),episode.get("end_tick")
        if type(start)!=int or type(end)!=int or start<0 or end<start:
            verdict.lack("movement episode boundary missing"); complete=False
        success=episode.get("success")
        if type(success)!=bool: verdict.lack("movement outcome unknown"); continue
        if success:
            if type(start)==int and type(end)==int and end-start>scenario["timeout_ticks"]: verdict.fail("claimed arrival after timeout")
            position=episode.get("arrival_position"); area=episode.get("arrival_area_id")
            geometry=isinstance(position,(list,tuple)) and len(position)==3
            if not geometry or area is None:
                verdict.lack("arrival geometry/area missing"); complete=False
            outside=area is not None and area!=scenario["goal_area_id"]
            if geometry:
                target=scenario["goal"]
                try: arrived=math.hypot(position[0]-target[0],position[1]-target[1])<=32 and abs(position[2]-target[2])<=18
                except (ValueError,TypeError): verdict.lack("arrival geometry invalid"); complete=False
                else: outside=outside or not arrived
            if outside: verdict.fail("claimed arrival outside registered area")
        if complete: slices.setdefault(category,[]).append(success)
    if expected.keys()-seen: verdict.lack("registered movement scenarios incomplete")
    result={}
    for category in {s["slice"] for s in expected.values()}:
        outcomes=slices.get(category,[])
        if len(outcomes)<frozen["thresholds"]["min_slice_episodes"]: verdict.lack("insufficient slice "+category)
        rate=sum(outcomes)/max(1,len(outcomes))
        threshold=frozen["thresholds"]["recovery_special_success" if category.startswith(("recovery","special")) else "ordinary_success"]
        if len(outcomes)>=frozen["thresholds"]["min_slice_episodes"] and rate<threshold: verdict.fail("movement slice "+category)
        result[category]={"count":len(outcomes),"success_rate":rate,"threshold":threshold}
    return result

def _decision_gate(report,frozen,seed,verdict):
    pairs=report.get("matches",[])
    if len(pairs)<frozen["thresholds"]["complete_mr12_matches_per_seed"]:
        verdict.lack("complete paired MR12 matches missing"); return {}
    try:
        ci=bootstrap_goal_matches_v4(pairs,seed=seed,**{k:frozen["bootstrap"][k] for k in ("resamples","confidence")})
    except KeyError: verdict.lack("complete match or bootstrap CI evidence missing"); return {}
    except ValueError as error: verdict.fail(str(error)); return {}
    if ci["ci"][0]<frozen["thresholds"]["winrate_delta_lower_bound"]: verdict.fail("winrate delta lower confidence bound")
    totals={k:0 for k in ("candidate_tasks_completed","candidate_tasks_total","baseline_tasks_completed","baseline_tasks_total")}
    complete_task_evidence=True
    for pair in pairs:
        if pair.get("baseline_sha256")!=frozen["baseline_hashes"]["fixed_tasks"]:
            verdict.lack("fixed task baseline provenance missing")
        for field in ("candidate_tasks_completed","candidate_tasks_total","baseline_tasks_completed","baseline_tasks_total",
                      "candidate_invalid_timeouts","baseline_invalid_timeouts","candidate_unknown_timeouts","baseline_unknown_timeouts"):
            if type(pair.get(field))!=int or pair[field]<0: verdict.lack("match task/timeout evidence missing")
        if all(type(pair.get(k))==int and pair[k]>=0 for k in totals):
            for key in totals: totals[key]+=pair[key]
            for prefix in ("candidate","baseline"):
                if pair[prefix+"_tasks_completed"]>pair[prefix+"_tasks_total"]: verdict.fail("impossible task completion count")
        else: complete_task_evidence=False
        lower=pair.get("candidate_lower_dependencies",{})
        baseline_lower=pair.get("baseline_lower_dependencies",{})
        if set(lower)!={"movement","combat","utility","navigation"} or any(not _hash(v) for v in lower.values()):
            verdict.lack("paired lower dependency evidence missing")
        elif lower!=baseline_lower: verdict.fail("paired lower models/executors differ")
        if type(pair.get("candidate_invalid_timeouts"))==int and type(pair.get("baseline_invalid_timeouts"))==int:
            if pair["candidate_invalid_timeouts"]>pair["baseline_invalid_timeouts"]: verdict.fail("invalid timeout exceeds baseline")
        if pair.get("candidate_unknown_timeouts",0) or pair.get("baseline_unknown_timeouts",0):
            verdict.lack("unknown timeout cannot be labeled valid or invalid")
    if complete_task_evidence and totals["candidate_tasks_total"]>0 and totals["baseline_tasks_total"]>0:
        if totals["candidate_tasks_completed"]/totals["candidate_tasks_total"]<totals["baseline_tasks_completed"]/totals["baseline_tasks_total"]:
            verdict.fail("candidate task completion below paired baseline")
    else: verdict.lack("task completion rate denominator unavailable")
    return ci

def _performance_gate(report,frozen,verdict):
    evidence=report.get("performance",{}); gates=frozen["thresholds"]
    required=("duration_s","server_hz","timescale","bot_count","isolated","new_sync_p99_ms","server_tick_p99_ms",
              "deadline_miss","bridge_fallback","python_fallback","source_age_verified","tick_processing_excludes_wait")
    for field in required:
        if field not in evidence or evidence[field] is None: verdict.lack("performance evidence missing "+field)
    duration=evidence.get("duration_s")
    if (type(duration) not in (int,float) or duration<gates["isolated_minutes"]*60 or
        evidence.get("server_hz")!=128 or evidence.get("timescale")!=1. or
        evidence.get("bot_count")!=10 or evidence.get("isolated") is not True):
        verdict.lack("isolated 10 bot 128Tick 1x 30-minute window incomplete")
    if evidence.get("source_age_verified") is not True or evidence.get("tick_processing_excludes_wait") is not True:
        verdict.lack("source age or tick processing measurement unverified")
    for field in ("new_sync_p99_ms","server_tick_p99_ms"):
        value=evidence.get(field)
        if value is None: continue
        if type(value) not in (int,float) or not math.isfinite(value): verdict.fail("invalid timing")
        elif value>gates[field]: verdict.fail("performance budget "+field)
    for field in ("deadline_miss","bridge_fallback","python_fallback"):
        value=evidence.get(field)
        if type(value)!=int: verdict.lack("performance counter unavailable")
        elif value!=0: verdict.fail("nonzero "+field)
    return evidence

def _validate_gate_thresholds(gates):
    minimum={"movement_episodes_per_seed":200,"ordinary_success":.95,"recovery_special_success":.90,
             "min_slice_episodes":20,"complete_mr12_matches_per_seed":30,"isolated_minutes":30,
             "winrate_delta_lower_bound":-.05}
    maximum={"new_sync_p99_ms":2.,"server_tick_p99_ms":7.8125,"fp32_max_abs_error":1e-4}
    fixed={"schema":"goal-control-gate-v4","purpose":"test_only","bootstrap_confidence":.95,
           "timescale":1.,"bot_count":10,"deadline_miss":0,"fallback":0}
    for key,bound in {**minimum,**maximum}.items():
        value=gates.get(key)
        if (type(value) not in (int,float) or not math.isfinite(value) or
            (key in minimum and value<bound) or (key in maximum and value>bound)):
            raise ValueError("frozen threshold weakens registered gate: "+key)
    if any(gates.get(key)!=value for key,value in fixed.items()):
        raise ValueError("frozen threshold fixed contract mismatch")


def evaluate_goal_reports(reports,frozen_gate_manifest: Path,*,suite="full") -> GoalGateReportV4:
    path=Path(frozen_gate_manifest); frozen=json.loads(path.read_text(encoding="utf-8"))
    digest=hashlib.sha256(path.read_bytes()).hexdigest(); overall=_Verdict(); details={}
    if frozen.get("schema")!="goal-gate-manifest-v4": raise ValueError("native frozen V4 gate manifest required")
    require_test_only(frozen["purpose"])
    _validate_gate_thresholds(frozen["thresholds"])
    if frozen["seeds"]!=[7,17,29] or frozen["bootstrap"]["unit"]!="complete_match":
        raise ValueError("registered seed and whole-match bootstrap required")
    if suite not in {"movement","utility","decision","performance","control","numerics","data","full"}:
        raise ValueError("unknown goal gate component")
    indexed={}
    for report in reports:
        seed=report.get("seed")
        if seed not in (7,17,29) or seed in indexed: overall.fail("duplicate or unregistered report seed"); continue
        indexed[seed]=report
    components=("movement","utility","decision","performance","control","numerics","data") if suite=="full" else (suite,)
    for seed in (7,17,29):
        verdict=_Verdict(); evidence={}
        report=indexed.get(seed)
        if report is None:
            verdict.lack("missing seed report")
        else:
            if report.get("schema")!="goal-evaluation-seed-v4" or report.get("purpose")!="test_only":
                verdict.fail("report schema or purpose mismatch")
            if report.get("suite_sha256")!=digest: verdict.fail("frozen suite hash mismatch")
            if not _hash(report.get("package_sha256")): verdict.lack("complete package full hash missing")
            if _nonfinite(report): verdict.fail("nonfinite report measurement")
            for key in ("abnormal_exit","identity_checked","control_consistent"):
                value=report.get(key)
                if type(value)!=bool: verdict.lack("missing "+key)
                elif value==(key=="abnormal_exit"): verdict.fail(key+" contract failed")
            for key in ("bridge_fallback","python_fallback"):
                if type(report.get(key))!=int: verdict.lack("fallback counters unavailable")
                elif report[key]!=0: verdict.fail("nonzero "+key)
            for component in components:
                if component=="movement": evidence[component]=_movement_gate(report,frozen,seed,verdict)
                elif component=="decision": evidence[component]=_decision_gate(report,frozen,seed,verdict)
                elif component=="performance": evidence[component]=_performance_gate(report,frozen,verdict)
                elif component=="utility":
                    actions=frozen["utility_actions"]; evidence[component]={}
                    if not actions: verdict.lack("no qualified utility actions")
                    for action in actions:
                        trials=report.get("utility",{}).get(str(action),[])
                        result=evaluate_utility_trials_v4(trials); evidence[component][action]=result
                        if result["status"]=="failed": verdict.fail("utility action "+str(action))
                        elif result["status"]!="passed": verdict.lack("utility trials incomplete "+str(action))
                elif component=="control":
                    control=report.get("control",{}); evidence[component]=control
                    for key in ("identity_restore_checked","operation_dedup_checked","world_move_after_turn_checked","single_usercmd_writer"):
                        if control.get(key) is not True: verdict.lack("control evidence "+key)
                    if type(control.get("stop_old_task_max_ticks"))!=int: verdict.lack("old task stop measurement")
                    elif control["stop_old_task_max_ticks"]>2: verdict.fail("old task continued beyond two ticks")
                    if type(control.get("double_writes"))!=int: verdict.lack("channel writer measurement")
                    elif control["double_writes"]!=0: verdict.fail("conflicting command writers")
                elif component=="numerics":
                    numeric=report.get("numerics",{}); evidence[component]=numeric
                    for kind in ("movement","decision"):
                        model=numeric.get("models",{}).get(kind,{})
                        if (model.get("status")!="passed" or model.get("precision")!="fp32" or
                            model.get("batches")!=[1,5,10] or not _hash(model.get("onnx_sha256"))):
                            verdict.lack("FP32 boundary numerical evidence missing")
                        error=model.get("max_abs_error")
                        if type(error) not in (int,float): verdict.lack("FP32 max error missing")
                        elif not math.isfinite(error) or error>1e-4: verdict.fail("FP32 numerical mismatch")
                elif component=="data":
                    data=report.get("data",{}); evidence[component]=data
                    for key in ("complete_match_split","train_only_statistics","source_command_alignment","real_parameter_updates"):
                        value=data.get(key)
                        if value is False: verdict.fail("data/training contract "+key)
                        elif value is not True: verdict.lack("data/training evidence "+key)
                    count=data.get("test_fit_access_count")
                    if type(count)!=int or count<0: verdict.lack("test fit access audit missing")
                    elif count: verdict.fail("test used for fitting")
        details[seed]={"status":verdict.status,"reasons":verdict.reasons,"evidence":evidence}
        overall.failed.extend(f"seed {seed}: {r}" for r in verdict.failed)
        overall.missing.extend(f"seed {seed}: {r}" for r in verdict.missing)
    qualified=overall.status=="passed" and frozen.get("source")=="frozen-live-scenarios-v4"
    return GoalGateReportV4(overall.status,suite,digest,details,overall.reasons,qualified)


def evaluate_goal_cli(args,cfg):
    from dataclasses import asdict
    if not args.reports: raise ValueError("--reports requires actual seed report files")
    if args.output is not None and Path(args.output).exists():
        raise FileExistsError("evaluation reports are immutable; use a fresh output")
    reports=[]; inputs=[]
    for path in args.reports:
        path=Path(path); raw=path.read_bytes(); value=json.loads(raw)
        reports.extend(value if isinstance(value,list) else [value])
        inputs.append({"path":str(path.resolve()),"sha256":hashlib.sha256(raw).hexdigest()})
    result=asdict(evaluate_goal_reports(reports,Path(args.suite),suite=args.component))
    result["input_reports"]=inputs
    encoded=json.dumps(result,sort_keys=True,allow_nan=False)
    if args.output is not None and not args.dry_run:
        output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
        with output.open("x",encoding="utf-8") as stream: stream.write(encoded)
    print(encoded)
    return {"passed":0,"failed":1,"indeterminate":2}[result["status"]]
