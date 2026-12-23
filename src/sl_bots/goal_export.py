"""Complete test-only V4 packages and fixed FP32 neural exports."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,math,os,shutil,time,uuid
import numpy as np
from .lineage import require_test_only
from .export import _sha256_file

MOVEMENT_INPUTS=("observation","goal_context","path_points","path_mask","feedback")
DECISION_INPUTS=("observation","context","candidates","candidate_mask","hidden")
MOVEMENT_OUTPUTS=("move_logits","stance_logits","jump_logits","plan_embedding")
DECISION_OUTPUTS=("command_logits","task_logits","region_logits","local_logits","via_region_logits",
    "via_local_logits","look_region_logits","look_local_logits","silent_logits","engagement_logits",
    "weapon_logits","buy_logits","reload_logits","next_hidden","value","via_none_logits","look_none_logits")
PACKAGE_ROLES=("decision","movement","nav_graph","anchors","utility","training_config","dataset",
    "decision_training","movement_training","native","bridge","combat","mimic","nav_provider","numerics","utility_server")
PYTHON_CONTROL_SOURCES=("runtime","goal_runtime","goal_tasks","goal_navigation","goal_contracts",
    "get5_control","contracts","goal_export","lineage","export","goal_evaluation")

def goal_example_inputs(kind,batch=2):
    import torch
    if kind not in {"movement","decision"} or not 1<=batch<=10: raise ValueError("invalid model/batch")
    observation=torch.zeros(batch,256)
    observation[:,6]=2/255.; observation[:,10]=100/255.
    if kind=="movement":
        goal=torch.zeros(batch,32); goal[:,0]=1.; goal[:,6]=.125
        path=torch.zeros(batch,3,8); path[:,:,0]=.1
        mask=torch.ones(batch,3,dtype=torch.bool); mask[0,2]=False
        return observation,goal,path,mask,torch.zeros(batch,16)
    context=torch.zeros(batch,32)
    candidates=torch.zeros(batch,2,4,16); candidates[...,0]=1.
    candidates[:,0,:,5]=.1; candidates[:,1,:,6]=-.15
    candidate_mask=torch.ones(batch,6,2,4,dtype=torch.bool)
    candidate_mask[0]=False
    return observation,context,candidates,candidate_mask,torch.zeros(batch,256)

def _goal_export_wrapper(model,kind):
    import torch
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.policy=model
        def forward(self,*args):
            output=self.policy(*args)
            names=MOVEMENT_OUTPUTS if kind=="movement" else DECISION_OUTPUTS
            return tuple(getattr(output,key) for key in names)
    return Wrapper()

def export_goal_model(model,kind,path):
    import copy,torch,onnx
    from .goal_model import GoalMovementPolicyV4,GoalDecisionPolicyV4
    expected=GoalMovementPolicyV4 if kind=="movement" else GoalDecisionPolicyV4 if kind=="decision" else None
    if expected is None or not isinstance(model,expected): raise ValueError("only native V4 model semantics may export")
    policy=copy.deepcopy(model).cpu().float().eval(); wrapper=_goal_export_wrapper(policy,kind)
    names=MOVEMENT_INPUTS if kind=="movement" else DECISION_INPUTS
    outputs=MOVEMENT_OUTPUTS if kind=="movement" else DECISION_OUTPUTS
    dynamic={name:{0:"batch"} for name in (*names,*outputs)}
    if kind=="decision":
        dynamic["candidates"].update({1:"regions",2:"locals_plus_region"})
        dynamic["candidate_mask"].update({2:"regions",3:"locals_plus_region"})
        dynamic["region_logits"].update({2:"regions"})
        dynamic["local_logits"].update({2:"regions",3:"locals"})
        for prefix in ("via","look"):
            dynamic[prefix+"_region_logits"].update({1:"regions"})
            dynamic[prefix+"_local_logits"].update({1:"regions",2:"locals"})
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(wrapper,goal_example_inputs(kind,2),str(path),input_names=list(names),
        output_names=list(outputs),dynamic_axes=dynamic,opset_version=17,dynamo=False,
        export_params=True,do_constant_folding=True)
    graph=onnx.load(str(path)); onnx.checker.check_model(graph)
    if any(t.data_type in {onnx.TensorProto.FLOAT16,onnx.TensorProto.DOUBLE} for t in graph.graph.initializer):
        raise ValueError("FP32 package cannot contain FP16/FP64 weights")
    return {"kind":kind,"path":str(path),"sha256":_sha256_file(path),"precision":"fp32",
            "dynamic_batch":[1,10],"inputs":names,"outputs":outputs}


def verify_goal_onnx(model,kind,path,*,batches=(1,5,10),threads=2):
    import copy,torch,onnxruntime as ort
    policy=copy.deepcopy(model).cpu().float().eval(); wrapper=_goal_export_wrapper(policy,kind)
    names=MOVEMENT_INPUTS if kind=="movement" else DECISION_INPUTS
    options=ort.SessionOptions(); options.intra_op_num_threads=threads; options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    if tuple(x.name for x in session.get_inputs())!=names: raise ValueError("model input ABI mismatch")
    records=[]; worst=0.
    def compare(args,case,batch):
        nonlocal worst
        with torch.inference_mode(): expected=[v.numpy() for v in wrapper(*args)]
        actual=session.run(None,{name:value.numpy() for name,value in zip(names,args)})
        if len(actual)!=len(expected) or any(a.shape!=b.shape for a,b in zip(actual,expected)):
            raise ValueError("eager/ORT output shape mismatch")
        if any(not np.isfinite(x).all() for x in (*actual,*expected)): raise ValueError("nonfinite FP32 output")
        error=max(float(np.max(np.abs(a-b))) for a,b in zip(actual,expected))
        worst=max(worst,error); records.append({"case":case,"batch":batch,"max_abs_error":error})
        return actual
    for batch in batches:
        original=list(goal_example_inputs(kind,batch))
        empty=[v.clone() for v in original]
        if kind=="decision": empty[3].fill_(False)
        else: empty[3].fill_(False)
        compare(empty,"empty",batch)
        mixed=[v.clone() for v in original]
        mixed[0][:,44]=40/255.; mixed[0][:,46]=1.; mixed[0][:,47]=25/255.
        if batch>1:
            mixed[0][1:,56]=50/255.; mixed[0][1:,58]=1.; mixed[0][1:,59]=28/255.
        if kind=="decision":
            mixed[3].fill_(True); mixed[3][:,:,1,2]=False
            mixed[4][:,0]=.125
        compare(mixed,"mixed",batch)
        alternate=[v.clone() for v in mixed]
        alternate[1][:,6 if kind=="movement" else 26]=-.25
        compare(alternate,"alternate_goal",batch)
        permuted=[v.clone() for v in mixed]
        if kind=="decision":
            permuted[2]=permuted[2][:,[1,0]][:,:,[0,3,2,1]]
            permuted[3]=permuted[3][:,:,[1,0]][:,:,:,[0,3,2,1]]
        else:
            permuted[2]=permuted[2][:,[2,1,0]]; permuted[3]=permuted[3][:,[2,1,0]]
        compare(permuted,"permutation",batch)
        if kind=="decision":
            dynamic=[v.clone() for v in mixed]
            dynamic[2]=dynamic[2][:,:1,:2]; dynamic[3]=dynamic[3][:,:,:1,:2]
            compare(dynamic,"dynamic_candidates",batch)
        if batch>1:
            own=[v[:1].clone() for v in mixed]
            reference=compare(own,"neighbor_reference",1)
            neighbors=[v.clone() for v in mixed]
            neighbors[0][1:]=0.; neighbors[1][1:]=.3
            result=compare(neighbors,"neighbor",batch)
            error=max(float(np.max(np.abs(a[:1]-b))) for a,b in zip(result,reference))
            worst=max(worst,error); records.append({"case":"neighbor_isolation","batch":batch,"max_abs_error":error})
    if worst>1e-4: raise ValueError(f"FP32 eager/ORT max_abs_error={worst} exceeds 1e-4")
    return {"schema":"goal-onnx-numerics-v4","purpose":"test_only","kind":kind,"precision":"fp32",
            "onnx_sha256":_sha256_file(Path(path)),"status":"passed","max_abs_error":worst,
            "batches":list(batches),"cases":sorted({x["case"] for x in records}),"records":records,
            "provider":"CPUExecutionProvider","threads":threads}



@dataclass(frozen=True)
class GoalControlPackageV4:
    root: Path
    metadata: dict
    sha256: str
    def file(self,role):
        return self.root/self.metadata["files"][role]["path"]
    @property
    def live_ready(self):
        return self.metadata["nav_provenance"]=="live-nav-provider"

def validate_goal_python_sources(package: GoalControlPackageV4):
    """Check executing source before a live control handoff; never import bundle code."""
    source=Path(__file__).resolve().parent
    for name in PYTHON_CONTROL_SOURCES:
        descriptor=package.metadata["files"].get("python_"+name)
        if descriptor is None or _sha256_file(source/(name+".py"))!=descriptor["sha256"]:
            raise ValueError("executing Python differs from complete package: "+name)

def _full_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def load_goal_package(path: Path) -> GoalControlPackageV4:
    root=Path(path).resolve()
    try:
        metadata=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
        marker=json.loads((root/"complete.json").read_text(encoding="utf-8"))
        digest=_sha256_file(root/"manifest.json")
        if marker!={"schema":"goal-package-complete-v4","manifest_sha256":digest}:
            raise ValueError("incomplete package commit marker")
        if metadata["schema"]!="goal-control-package-v4": raise ValueError("native V4 bundle required")
        require_test_only(metadata["purpose"]); require_test_only(metadata["lineage"]["purpose"])
        for parent in metadata["lineage"]["parents"]:
            require_test_only(parent["purpose"])
            if not _full_hash(parent["sha256"]): raise ValueError("invalid parent hash")
        if not metadata["lineage"]["parents"]: raise ValueError("package lineage required")
        if metadata["abi"]!={"ipc":4,"protocol_schema":2,"combat":4,"utility":4,"models":4}:
            raise ValueError("ABI mismatch")
        if metadata["seed"] not in (7,17,29) or metadata["registered_seeds"]!=[7,17,29]:
            raise ValueError("registered seeds required")
        if type(metadata["generation"]) is not int or not 0<=metadata["generation"]<2**31:
            raise ValueError("invalid generation")
        rates=metadata["runtime"]
        if rates["server_hz"]!=128 or rates["hard_min_ticks"]!=2: raise ValueError("invalid runtime")
        for key in ("decision_hz","movement_hz"):
            if type(rates[key]) is not int or not 2<=rates[key]<=64 or 128%rates[key]:
                raise ValueError("invalid inference frequency")
        if metadata["map"]["name"]!="de_mirage": raise ValueError("wrong map")
        for field in ("bsp_sha256","nav_sha256","graph_sha256"):
            if not _full_hash(metadata["map"][field]): raise ValueError("missing map hash")
        semantics=metadata["semantics"]
        required={"precision":"fp32","dynamic_batch":[1,10],"angle_unit":"degrees",
            "move_unit":"world_units_per_second","jump_semantics":"rising_edge_request",
            "movement_horizons_s":[0.,.125,.25],"hidden_schema":"gru256_per_bot"}
        if any(semantics[k]!=v for k,v in required.items()): raise ValueError("model semantics mismatch")
        if metadata["nav_provenance"] not in {"synthetic-contract","live-nav-provider"}:
            raise ValueError("navigation provenance required")
        if type(metadata["qualified"]) is not bool: raise ValueError("qualification required")
        files=metadata["files"]
        if not set(PACKAGE_ROLES)<=files.keys(): raise ValueError("missing package dependency")
        if metadata["nav_provenance"]=="live-nav-provider" and any("python_"+name not in files for name in PYTHON_CONTROL_SOURCES):
            raise ValueError("missing executing Python dependency")
        for role,descriptor in files.items():
            relative=Path(descriptor["path"])
            actual=(root/relative).resolve()
            if relative.is_absolute() or root not in actual.parents or not actual.is_file():
                raise ValueError("dependency outside complete package")
            if not _full_hash(descriptor["sha256"]) or _sha256_file(actual)!=descriptor["sha256"]:
                raise ValueError("dependency hash mismatch: "+role)
        if metadata["map"]["graph_sha256"]!=files["nav_graph"]["sha256"]:
            raise ValueError("graph/map hash mismatch")
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as error:
        raise ValueError("incomplete or invalid V4 bundle") from error
    return GoalControlPackageV4(root,metadata,digest)

def install_goal_package(package: GoalControlPackageV4,target: Path) -> GoalControlPackageV4:
    source=load_goal_package(package.root); target=Path(target).resolve()
    if target.exists(): raise FileExistsError("complete bundle installation never overwrites a generation")
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=target.parent/("."+target.name+"-"+uuid.uuid4().hex+".partial")
    try:
        shutil.copytree(source.root,stage)
        load_goal_package(stage)
        os.rename(stage,target)
        return load_goal_package(target)
    finally:
        if stage.exists() and stage.resolve().parent==target.parent: shutil.rmtree(stage)


def _kv(value,indent=0):
    prefix="\t"*indent
    def quote(item):
        text=str(item).replace("\\","/")
        if any(c in text for c in ('"',"\n","\r")): raise ValueError("invalid KeyValues scalar")
        return '"'+text+'"'
    lines=[]
    for key,item in value.items():
        if isinstance(item,dict):
            lines.extend([prefix+quote(key),prefix+"{",_kv(item,indent+1),prefix+"}"])
        elif isinstance(item,(list,tuple)):
            lines.append(prefix+quote(key)+" "+quote(" ".join(map(str,item))))
        else: lines.append(prefix+quote(key)+" "+quote(int(item) if isinstance(item,bool) else item))
    return "\n".join(lines)

def _utility_server_catalog(raw,root,assets_root=None):
    actions={}
    for entry in raw["actions"]:
        if not entry["available"]: continue
        report=json.loads(((assets_root or root)/entry["validation"]).read_text(encoding="utf-8"))
        trials=[t for t in report["trials"] if t["within_tolerance"] is True]
        actions[str(entry["id"])]={"available":1,"id":entry["id"],"area_id":entry["area_id"],
            "tickrate":128,"validated_trials":len(trials),
            "release_success":sum(t.get("legal_released") is True for t in trials)/len(trials),
            "effect_success":sum(t.get("effect_observed") is True for t in trials)/len(trials),
            "joint_success":sum(t.get("legal_released") is True and t.get("effect_observed") is True
                                for t in trials)/len(trials),
            "record":str(root/entry["record"]),"record_sha256":entry["record_sha256"],
            "tickrate_evidence":str(root/entry["tickrate_evidence"]),"evidence_sha256":entry["evidence_sha256"],
            "start_velocity":entry["start_velocity"],"stance":entry["stance"],
            "xy_tolerance":entry["tolerance"]["xy"],"z_tolerance":entry["tolerance"]["z"],
            "angle_tolerance":entry["tolerance"]["angle"],"velocity_tolerance":entry["tolerance"]["velocity"],
            "effect_position":entry["effect_region"]["center"],"effect_radius":entry["effect_region"]["radius"],
            "effect_event":entry["effect_event"],"effect_timeout_ticks":entry.get("effect_timeout_ticks",512)}
    return _kv({"GoalUtilityCatalogV4":{"schema":4,"tickrate":128,"map":"de_mirage","actions":actions}})

def _server_package_kv(metadata,manifest_hash,completion_hash):
    return _kv({"GoalControlPackageV4":{
        "schema":4,"purpose":"test_only","manifest_sha256":manifest_hash,"completion_sha256":completion_hash,
        "generation":metadata["generation"],"ipc_abi":4,"protocol_schema":2,"combat_abi":4,"utility_abi":4,
        "model_abi":4,"map":"de_mirage","bsp_sha256":metadata["map"]["bsp_sha256"],
        "nav_sha256":metadata["map"]["nav_sha256"],"server_hz":128,
        "decision_hz":metadata["runtime"]["decision_hz"],"movement_hz":metadata["runtime"]["movement_hz"],
        "hard_min_ticks":2,"precision":"fp32","live_nav_provider":metadata["nav_provenance"]=="live-nav-provider",
        "files":metadata["files"]}})

def export_goal_package(checkpoints,dependency_manifests,output: Path) -> GoalControlPackageV4:
    import copy,torch
    from .goal_model import GoalMovementPolicyV4,GoalDecisionPolicyV4
    from .goal_tasks import load_utility_catalog
    output=Path(output).resolve()
    if output.exists(): raise FileExistsError("generation already exists")
    metadata=copy.deepcopy(dependency_manifests["metadata"])
    require_test_only(metadata["purpose"])
    sources={k:Path(v).resolve() for k,v in dependency_manifests["files"].items()}
    for name in PYTHON_CONTROL_SOURCES:
        sources.setdefault("python_"+name,Path(__file__).resolve().parent/(name+".py"))
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=output.parent/("."+output.name+"-"+uuid.uuid4().hex+".partial")
    stage.mkdir(); files={}; parents=[]; numerics={}
    try:
        for role,source in sources.items():
            if role in {"decision","movement","numerics","utility_server"}:
                raise ValueError("model and generated roles cannot be replaced independently")
            target=stage/(role+source.suffix)
            shutil.copyfile(source,target)
            files[role]={"path":target.name,"sha256":_sha256_file(target)}
            parents.append({"purpose":"test_only","sha256":files[role]["sha256"]})
        for kind,cls in (("movement",GoalMovementPolicyV4),("decision",GoalDecisionPolicyV4)):
            checkpoint=Path(checkpoints[kind]).resolve(); state=torch.load(checkpoint,map_location="cpu",weights_only=False)
            if (state.get("schema")!="goal-checkpoint-v4" or state.get("purpose")!="test_only" or
                state.get("abi")!=4 or state.get("seed")!=metadata["seed"] or
                not state.get("stage","").startswith(kind+"-") or state.get("optimizer_updates",0)<1):
                raise ValueError("real native V4 training checkpoint required")
            training=json.loads((stage/files[kind+"_training"]["path"]).read_text(encoding="utf-8"))
            digest=_sha256_file(checkpoint)
            if training["checkpoint_sha256"]!=digest or training["purpose"]!="test_only":
                raise ValueError("training/checkpoint lineage mismatch")
            model=cls(); model.load_state_dict(state["model_state"],strict=True)
            target=stage/(kind+".fp32.onnx")
            export_goal_model(model,kind,target); numerics[kind]=verify_goal_onnx(model,kind,target)
            files[kind]={"path":target.name,"sha256":_sha256_file(target)}
            parents.append({"purpose":"test_only","sha256":digest})
        utility_path=stage/files["utility"]["path"]
        raw=json.loads(utility_path.read_text(encoding="utf-8"))
        for entry in raw["actions"]:
            for field,hash_field in (("record","record_sha256"),("tickrate_evidence","evidence_sha256"),("validation","validation_sha256")):
                if not entry.get(field): continue
                source=Path(entry[field])
                if not source.is_absolute(): source=sources["utility"].parent/source
                digest=_sha256_file(source)
                if digest!=entry[hash_field]: raise ValueError("utility asset hash mismatch")
                name="utility-"+digest+source.suffix; shutil.copyfile(source,stage/name)
                entry[field]=name; files["asset_"+digest]={"path":name,"sha256":digest}
        utility_path.write_text(json.dumps(raw,sort_keys=True,allow_nan=False),encoding="utf-8")
        files["utility"]["sha256"]=_sha256_file(utility_path)
        load_utility_catalog(utility_path,files["utility"]["sha256"])
        server=stage/"utility-server.kv"
        # Final immutable generation paths are used by the native record cache.
        server.write_text(_utility_server_catalog(raw,output,stage),encoding="utf-8")
        files["utility_server"]={"path":server.name,"sha256":_sha256_file(server)}
        numeric=stage/"numerics.json"
        numeric.write_text(json.dumps({"schema":"goal-package-numerics-v4","purpose":"test_only",
            "status":"passed","models":numerics},sort_keys=True,allow_nan=False),encoding="utf-8")
        files["numerics"]={"path":numeric.name,"sha256":_sha256_file(numeric)}
        metadata["files"]=files; metadata["lineage"]={"purpose":"test_only","parents":parents}
        manifest=stage/"manifest.json"
        manifest.write_text(json.dumps(metadata,sort_keys=True,allow_nan=False),encoding="utf-8")
        marker=stage/"complete.json"; digest=_sha256_file(manifest)
        marker.write_text(json.dumps({"schema":"goal-package-complete-v4","manifest_sha256":digest}),encoding="utf-8")
        (stage/"server-package.kv").write_text(_server_package_kv(metadata,digest,_sha256_file(marker)),encoding="utf-8")
        load_goal_package(stage); os.rename(stage,output)
        return load_goal_package(output)
    finally:
        if stage.exists() and stage.resolve().parent==output.parent: shutil.rmtree(stage)

def export_goal_cli(args,config):
    if args.manifest is None or args.output is None: raise ValueError("--manifest and --output required")
    value=json.loads(args.manifest.read_text(encoding="utf-8"))
    if value.get("schema")!="goal-package-input-v4" or value.get("purpose")!="test_only":
        raise ValueError("native test_only package input manifest required")
    if args.dry_run:
        print(json.dumps({"schema":value["schema"],"purpose":"test_only","status":"inputs_only"})); return 0
    package=export_goal_package(value["checkpoints"],value["dependencies"],args.output)
    print(json.dumps({"path":str(package.root),"sha256":package.sha256,"purpose":"test_only","live_ready":package.live_ready}))
    return 0
