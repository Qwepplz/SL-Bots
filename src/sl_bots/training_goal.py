"""V4 stage-specific learning and original-time recurrent policy contracts."""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,math,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .goal_model import GoalMovementPolicyV4,GoalDecisionPolicyV4
from .training_device import resolve_training_device
from .training_mappo import ppo_clip_objective
from .rewards import GoalRewardLedgerV4

def parameter_hash(model):
    digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def compute_interval_gae(rewards,values,terminated,truncated,duration_ticks,*,gamma_16hz=.99,lambda_16hz=.95):
    n=len(rewards)
    if len(values)!=n+1 or any(len(x)!=n for x in (terminated,truncated,duration_ticks)):
        raise ValueError("interval arrays must align with one final bootstrap value")
    if not 0<=gamma_16hz<=1 or not 0<=lambda_16hz<=1: raise ValueError("invalid discounts")
    if any(not math.isfinite(float(x)) for x in (*rewards,*values,*duration_ticks)):
        raise ValueError("nonfinite interval")
    if any(k<=0 for k in duration_ticks) or any(a and b for a,b in zip(terminated,truncated)):
        raise ValueError("positive duration and exclusive terminal/truncation required")
    advantages=[0.]*n; running=0.
    for i in range(n-1,-1,-1):
        gamma=gamma_16hz**(duration_ticks[i]/8); lam=lambda_16hz**(duration_ticks[i]/8)
        bootstrap=0. if terminated[i] else float(values[i+1])
        delta=float(rewards[i])+gamma*bootstrap-float(values[i])
        continuation=not (terminated[i] or truncated[i])
        running=delta+gamma*lam*continuation*running; advantages[i]=running
    return tuple(advantages),tuple(a+float(v) for a,v in zip(advantages,values))

def aggregate_interval_rewards(timed_rewards,*,gamma_16hz=.99):
    result=0.; previous=-1.
    for offset,reward in timed_rewards:
        if not all(math.isfinite(float(v)) for v in (offset,reward)) or offset<0 or offset<previous:
            raise ValueError("finite ordered reward offsets required")
        result+=gamma_16hz**(offset/8)*reward; previous=offset
    return result

def masked_categorical_loss(logits,labels,mask):
    valid=mask.bool()
    if not valid.any(): return logits.sum()*0.
    selected=labels[valid]
    if ((selected<0)|(selected>=logits.shape[-1])).any(): raise ValueError("valid class outside action space")
    return F.cross_entropy(logits[valid],selected,reduction="mean")

def movement_bc_loss(output,labels,masks):
    return sum(weight*masked_categorical_loss(getattr(output,k+"_logits")[:,h],labels[k][:,h],masks[k][:,h])
               for k in ("move","stance","jump") for h,weight in enumerate((1.,.5,.25)))

def unroll_goal_decisions(model,inputs,reset_mask,*,initial_hidden=None,burn_in=0,tbptt=32):
    time,batch=inputs["observation"].shape[:2]
    if reset_mask.shape!=(time,batch) or burn_in<0 or tbptt<=0: raise ValueError("invalid sequence boundaries")
    hidden=inputs["observation"].new_zeros(batch,256) if initial_hidden is None else initial_hidden
    outputs=[]; states=[]
    for index in range(time):
        hidden=hidden.masked_fill(reset_mask[index,:,None],0.)
        if index==burn_in or (index>burn_in and (index-burn_in)%tbptt==0): hidden=hidden.detach()
        states.append(hidden)
        with torch.set_grad_enabled(torch.is_grad_enabled() and index>=burn_in):
            output=model(*(inputs[k][index] for k in ("observation","context","candidates","candidate_mask")),hidden)
        outputs.append(output); hidden=output.next_hidden
    return outputs,states

def movement_log_prob(logits,sampled,masks):
    result=next(iter(logits.values())).new_zeros(sampled["move"].shape[0])
    for key,value in logits.items():
        mask=masks[key].bool(); safe=sampled[key].masked_fill(~mask,0)
        log_prob=F.log_softmax(value,-1).gather(-1,safe[...,None]).squeeze(-1)
        result+=(log_prob*mask).sum(-1)
    return result

def _decision_distributions(output,actions):
    row=torch.arange(output.command_logits.shape[0],device=output.command_logits.device)
    task=actions["task"]; region=actions["region"]
    result={k:getattr(output,k+"_logits") for k in ("command","task","silent","engagement","weapon","buy","reload","via_none","look_none")}
    result["region"]=output.region_logits[row,task]
    result["local"]=output.local_logits[row,task,region]
    for prefix in ("via","look"):
        result[prefix+"_region"]=getattr(output,prefix+"_region_logits")
        result[prefix+"_local"]=getattr(output,prefix+"_local_logits")[row,actions[prefix+"_region"]]
    for key,mask in actions.get("_head_masks",{}).items(): result[key]=result[key].masked_fill(~mask,-1e9)
    return result

def sample_goal_decision(output,candidate_mask,*,head_masks=None):
    row=torch.arange(output.command_logits.shape[0],device=output.command_logits.device)
    def sample(logits): return torch.distributions.Categorical(logits=logits).sample()
    actions={"_head_masks":head_masks or {}}
    def masked(key,logits): return logits.masked_fill(~head_masks[key],-1e9) if head_masks and key in head_masks else logits
    for k in ("command","task","silent","engagement","weapon","buy","reload","via_none","look_none"):
        actions[k]=sample(masked(k,getattr(output,k+"_logits")))
    actions["region"]=sample(output.region_logits[row,actions["task"]])
    actions["local"]=sample(output.local_logits[row,actions["task"],actions["region"]])
    replace=actions["command"]==1
    actions["_active"]={k:torch.ones_like(replace) for k in actions if not k.startswith("_")}
    for k in ("task","region","local","via_none","look_none"): actions["_active"][k]=replace
    for prefix in ("via","look"):
        actions[prefix+"_region"]=sample(getattr(output,prefix+"_region_logits"))
        actions[prefix+"_local"]=sample(getattr(output,prefix+"_local_logits")[row,actions[prefix+"_region"]])
        enabled=replace&(actions[prefix+"_none"]==1)
        actions["_active"][prefix+"_region"]=enabled; actions["_active"][prefix+"_local"]=enabled
    return actions

def decision_log_prob(output,actions):
    distributions=_decision_distributions(output,actions)
    result=output.command_logits.new_zeros(output.command_logits.shape[0])
    for key,logits in distributions.items():
        valid=actions["_active"][key]
        lp=F.log_softmax(logits,-1).gather(-1,actions[key][:,None]).squeeze(-1)
        result+=lp*valid
    return result

def goal_ppo_actor_loss(logits,sampled,old_log_prob,advantages,masks,override_mask,*,clip=.2):
    current=movement_log_prob(logits,sampled,masks)
    valid=override_mask==0
    valid&=torch.stack([m.bool().any(-1) for m in masks.values()]).any(0)
    if not valid.any(): return current.sum()*0.,{"actor_samples":0,"approx_kl":0.,"clip_fraction":0.}
    loss,fraction=ppo_clip_objective(current[valid],old_log_prob[valid],advantages[valid],clip_ratio=clip)
    return loss,{"actor_samples":int(valid.sum()),"approx_kl":float((old_log_prob[valid]-current[valid]).mean().detach()),
                 "clip_fraction":float(fraction.detach())}

def decision_bc_loss(output,labels,masks):
    actions={**labels,"_active":masks}
    logits=_decision_distributions(output,actions)
    return sum(masked_categorical_loss(v,labels[k],masks[k]) for k,v in logits.items())

class GoalBcTrainerV4:
    def __init__(self,stage,*,device="cuda",seed=7):
        if stage not in {"movement","decision"} or seed not in {7,17,29}: raise ValueError("invalid stage/seed")
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self.stage=stage; self.device=resolve_training_device(device)
        self.model=(GoalMovementPolicyV4() if stage=="movement" else GoalDecisionPolicyV4()).to(self.device)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=4e-5 if stage=="movement" else 1e-4,weight_decay=1e-4)
        self.updates=0
    def loss(self,batch):
        if self.stage=="movement": return movement_bc_loss(self.model(*batch["inputs"]),batch["labels"],batch["masks"])
        outputs,_=unroll_goal_decisions(self.model,batch["inputs"],batch["reset_mask"],
            initial_hidden=batch.get("initial_hidden"),burn_in=batch.get("burn_in",8))
        self.last_hidden={"identities":batch.get("identities",()),"hidden":outputs[-1].next_hidden.detach().clone()}
        start=batch.get("burn_in",8)
        if start>=len(outputs): raise ValueError("sequence has no TBPTT training steps")
        return torch.stack([decision_bc_loss(o,{k:v[i] for k,v in batch["labels"].items()},
                           {k:v[i] for k,v in batch["masks"].items()}) for i,o in enumerate(outputs) if i>=start]).mean()
    def update(self,batch):
        self.optimizer.zero_grad(set_to_none=True); loss=self.loss(batch)
        if not torch.isfinite(loss): raise ValueError("nonfinite BC loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5)
        self.optimizer.step(); self.updates+=1
        return float(loss.detach())


class GoalCentralCriticV4(nn.Module):
    def __init__(self):
        super().__init__(); self.network=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,1))
    def forward(self,critic_features): return self.network(critic_features).squeeze(-1)

class GoalPpoTrainerV4:
    def __init__(self,stage,*,device="cuda",seed=7,actor=None,frozen_dependencies=None):
        if stage not in {"movement","decision"} or seed not in {7,17,29}: raise ValueError("invalid PPO stage/seed")
        torch.manual_seed(seed); self.device=resolve_training_device(device); self.stage=stage
        self.actor=(actor or (GoalMovementPolicyV4() if stage=="movement" else GoalDecisionPolicyV4())).to(self.device)
        self.critic=GoalCentralCriticV4().to(self.device)
        self.frozen=frozen_dependencies or {}; self.frozen_hashes={}
        for key,model in self.frozen.items():
            if model is self.actor: raise ValueError("actor cannot be its frozen dependency")
            model.requires_grad_(False); self.frozen_hashes[key]=parameter_hash(model)
        self.optimizer=torch.optim.AdamW(list(self.actor.parameters())+list(self.critic.parameters()),lr=1e-4,weight_decay=1e-4)
        self.updates=0
    def update(self,rollout,*,rehearsal_batch=None):
        if not rollout.get("opponent_version") or not rollout.get("dependencies"):
            raise ValueError("opponent version and dependency lineage required")
        self.optimizer.zero_grad(set_to_none=True)
        if self.stage=="movement":
            output=self.actor(*rollout["inputs"])
            logits={k:getattr(output,k+"_logits") for k in ("move","stance","jump")}
            actor_loss,metrics=goal_ppo_actor_loss(logits,rollout["sampled_action"],
                rollout["behavior_log_prob"],rollout["advantages"],rollout["masks"],rollout["override_mask"])
            if rehearsal_batch is not None:
                actor_loss+=movement_bc_loss(self.actor(*rehearsal_batch["inputs"]),rehearsal_batch["labels"],rehearsal_batch["masks"])
        else:
            outputs,_=unroll_goal_decisions(self.actor,rollout["inputs"],rollout["reset_mask"],
                initial_hidden=rollout.get("initial_hidden"),burn_in=rollout.get("burn_in",8))
            start=rollout.get("burn_in",8)
            if start>=len(outputs): raise ValueError("no recurrent optimization steps")
            current=torch.stack([decision_log_prob(o,{k:({j:x[i] for j,x in v.items()} if isinstance(v,dict) else v[i])
                for k,v in rollout["sampled_action"].items()}) for i,o in enumerate(outputs)])
            valid=(rollout["override_mask"]==0); valid[:start]=False
            if valid.any():
                old=rollout["behavior_log_prob"][valid]; new=current[valid]
                actor_loss,fraction=ppo_clip_objective(new,old,rollout["advantages"][valid])
                metrics={"actor_samples":int(valid.sum()),"approx_kl":float((old-new).mean().detach()),"clip_fraction":float(fraction.detach())}
            else: actor_loss=current.sum()*0.; metrics={"actor_samples":0,"approx_kl":0.,"clip_fraction":0.}
        prediction=self.critic(rollout["critic_features"].detach())
        critic_loss=F.mse_loss(prediction,rollout["returns"])
        loss=(actor_loss if metrics["actor_samples"] or rehearsal_batch is not None else 0.)+.5*critic_loss
        if not torch.isfinite(loss): raise ValueError("nonfinite PPO loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(list(self.actor.parameters())+list(self.critic.parameters()),.5)
        self.optimizer.step(); self.updates+=1
        for key,model in self.frozen.items():
            if parameter_hash(model)!=self.frozen_hashes[key]: raise RuntimeError("frozen dependency changed")
        return {**metrics,"loss":float(loss.detach()),"critic_loss":float(critic_loss.detach()),"updates":self.updates}

def prepare_goal_advantages(rollout):
    rewards=rollout["rewards"]; values=rollout["behavior_values"]
    if rewards.ndim!=2 or values.shape!=(rewards.shape[0]+1,rewards.shape[1]):
        raise ValueError("rollout values must include per-Bot legal final bootstrap")
    advantages=torch.empty_like(rewards); returns=torch.empty_like(rewards)
    for bot in range(rewards.shape[1]):
        a,r=compute_interval_gae(rewards[:,bot].tolist(),values[:,bot].tolist(),
              rollout["terminated"][:,bot].tolist(),rollout["truncated"][:,bot].tolist(),
              rollout["duration_ticks"][:,bot].tolist())
        advantages[:,bot]=advantages.new_tensor(a); returns[:,bot]=returns.new_tensor(r)
    return {**rollout,"advantages":advantages,"returns":returns}


def collate_goal_samples(samples,graph,stage,*,device="cpu",utility_catalog=None,task_history=None,decision_sources=None):
    from copy import deepcopy
    from dataclasses import replace
    from .goal_runtime import GoalTensorBuilderV4,InferenceInputV4
    from .goal_tasks import TaskControllerV4
    from .goal_contracts import DecisionIntentV4,TaskCommandV4,TaskKindV4,TaskStatusV4,ContextValidV4,TaskFeedbackV4
    if stage not in {"movement","decision"} or not samples: raise ValueError("nonempty explicit stage dataset required")
    def recorded_intent(labels,command):
        engagement=labels.get("engagement","hold_fire")
        if isinstance(engagement,int): engagement="visible_enemy" if engagement else "hold_fire"
        return DecisionIntentV4(command,TaskKindV4(labels.get("task",1)),
            labels.get("goal_key"),labels.get("via_anchor_key"),bool(labels.get("silent",False)),
            engagement,labels.get("look_anchor_key"),labels.get("weapon_select",labels.get("weapon",0)-1),
            labels.get("buy_action",labels.get("buy",-1)),bool(labels.get("reload",False)),
            labels.get("operation_id",0))
    def accept_recorded_result(controller,event):
        if controller.state.task_id!=event["input_task_id"]:
            raise ValueError("accepted decision task does not match replay history")
        state=controller.apply(recorded_intent(event["intent"],TaskCommandV4(event["intent"]["command"])),
            event["accepted_tick"],event["source_tick"])
        if state.task_id!=event["task_id"] or asdict(state.intent)!=event["installed_intent"]:
            raise ValueError("accepted decision installation disagrees with replay")
    traced=stage=="decision" and any(s.decision_events is not None for s in samples)
    if traced and any(s.decision_events is None for s in samples):
        raise ValueError("decision BC requires recorded accepted decision evidence")
    evidence=(decision_sources if decision_sources is not None else _decision_source_samples(samples)) if traced else {}
    frames=[]; model_samples=[]
    history={} if task_history is None else task_history
    for sample in samples:
        observation=sample.observation
        movement_supervised=any(any(sample.masks[k]) for k in ("move","stance","jump"))
        context={**sample.context,"identity":sample.identity,"nav_area_id":sample.context.get("nav_area_id"),
                 "teammates":sample.context.get("teammates",{}),"goal_positions":{},
                 "utility_actions":utility_catalog.actions if utility_catalog else {}}
        history_key=(stage,sample.identity,sample.match_id,sample.episode_id)
        if traced:
            entry=history.get(history_key)
            if entry is None:
                controller=TaskControllerV4(graph,sample.identity)
                first=evidence.get(sample.source_tick)
                if first is not None:
                    seed=first.decision_events[0]
                    if seed["input_installed_tick"]!=sample.source_tick:
                        raise ValueError("complete task feedback history requires the initial installation")
                    controller.apply(recorded_intent(seed["input_intent"],
                        TaskCommandV4(seed["input_intent"]["command"])),sample.source_tick)
                    controller.state.task_id=seed["input_task_id"]
                elif not observation.task_id:
                    controller.apply(DecisionIntentV4(),sample.source_tick)
                else:
                    raise ValueError("complete task feedback history requires initial decision input evidence")
                controller._next_id=controller.state.task_id+1
            else:
                controller,previous_tick=entry
                if sample.source_tick!=previous_tick+1:
                    raise ValueError("continuous task feedback history requires consecutive source ticks")
            for event in sample.decision_events:
                if event["phase"]=="before_decision": accept_recorded_result(controller,event)
            state=controller.state; task_id=state.task_id
            feedback=controller.observe(context,sample.source_tick)
            expected=evidence.get(sample.source_tick)
            if expected is not None:
                recorded=expected.decision_events[0]
                if (recorded["input_task_id"]!=task_id or recorded["input_installed_tick"]!=state.installed_tick or
                    recorded["input_intent"]!=asdict(state.intent)):
                    raise ValueError("recorded decision input disagrees with replayed task")
        else:
            current=sample.goal if stage=="movement" else sample.context.get("current_intent",{})
            hold_current=current.get("task")==TaskKindV4.HOLD and current.get("goal_key") is None
            if stage=="movement" and movement_supervised and not hold_current and (not current.get("goal_key") or context["nav_area_id"] is None):
                raise ValueError("movement BC requires a legal goal and current navigation evidence")
            task_id=sample.task_id if stage=="movement" else observation.task_id
            persistent=bool(observation.context_valid_mask&ContextValidV4.TASK and task_id>0)
            controller=history.get(history_key) if persistent else None
            if stage=="decision" and not current and persistent:
                if controller is not None and controller.state.task_id==task_id:
                    current=asdict(controller.state.intent)
                else: raise ValueError("known task requires recorded current intent")
            command=TaskCommandV4.REPLACE
            if controller is not None and controller.state.task_id==task_id:
                if sample.source_tick!=controller.state.confirmed_tick+1:
                    raise ValueError("continuous task feedback history requires consecutive source ticks")
                command=TaskCommandV4.KEEP
            else:
                controller=TaskControllerV4(graph,sample.identity)
            state=controller.apply(recorded_intent(current,command),sample.source_tick)
            state.task_id=task_id
            feedback=controller.observe(context,sample.source_tick)
            if persistent: history[history_key]=controller
        if stage=="movement" and movement_supervised and (feedback.status==TaskStatusV4.FAILED or
            (state.route is not None and (state.route.status!="running" or state.route.failed))):
            raise ValueError("unreachable goal cannot supervise route-conditioned movement")
        if decision_sources is None or sample.source_tick in decision_sources:
            frames.append(InferenceInputV4(sample.identity,0,sample.source_tick,task_id,observation,
                          context,deepcopy(state),feedback,None))
            label=sample if decision_sources is None else decision_sources[sample.source_tick]
            model_samples.append(replace(sample,goal=label.goal,masks=label.masks,
                override_mask=label.override_mask,duration_s=label.duration_s))
        if traced:
            for event in sample.decision_events:
                if event["phase"]=="after_decision": accept_recorded_result(controller,event)
            controller.observe(context,sample.source_tick)  # Runtime builds the movement frame next.
            for event in sample.decision_events:
                if event["phase"]=="after_movement": accept_recorded_result(controller,event)
            history[history_key]=(controller,sample.source_tick)
    if not frames: return None
    samples=model_samples
    arrays,groups=GoalTensorBuilderV4(graph,utility_catalog).build(frames)
    if stage=="movement":
        inputs=tuple(torch.as_tensor(arrays[k],device=device) for k in ("observation","goal_context","path_points","path_mask","feedback"))
        return {"inputs":inputs,"labels":{k:torch.tensor([s.action[k] for s in samples],device=device) for k in ("move","stance","jump")},
                "masks":{k:torch.tensor([[m and not s.override_mask for m in s.masks[k]] for s in samples],device=device) for k in ("move","stance","jump")}}
    names=("command","task","region","local","silent","engagement","weapon","buy","reload","via_none","look_none",
           "via_region","via_local","look_region","look_local")
    labels={k:torch.zeros(len(samples),dtype=torch.long,device=device) for k in names}
    masks={k:torch.zeros(len(samples),dtype=torch.bool,device=device) for k in names}
    for b,s in enumerate(samples):
        if not s.masks.get("decision") or s.override_mask: continue
        goal=s.goal; command=int(goal.get("command",1)); task=int(goal.get("task",1))
        if not 0<=command<=2 or not 0<=task<6: raise ValueError("invalid teacher command/task")
        labels["command"][b]=command; masks["command"][b]="command" in goal
        if command==1:
            choice=next(((r,l) for r,g in enumerate(groups[b]) for l,c in enumerate(g)
                         if c.key==goal.get("goal_key") and arrays["candidate_mask"][b,task,r,l+1]),None)
            if choice is None:
                masks["command"][b]=False; continue
            labels["task"][b]=task; labels["region"][b],labels["local"][b]=choice
            for k in ("task","region","local"): masks[k][b]=True
        for k in ("silent","engagement","weapon","buy","reload","via_none","look_none"):
            if k in goal: labels[k][b]=int(goal[k]); masks[k][b]=True
        for prefix in ("via","look"):
            key=prefix+"_anchor_key"
            if key not in goal: continue
            if goal[key] is None:
                masks[prefix+"_none"][b]=True
                continue
            choice=next(((r,l) for r,g in enumerate(groups[b]) for l,c in enumerate(g)
                if c.key==goal[key] and c.kind.value==0 and arrays["candidate_mask"][b,0,r,l+1]),None)
            if choice is None: continue
            labels[prefix+"_none"][b]=1; masks[prefix+"_none"][b]=True
            labels[prefix+"_region"][b],labels[prefix+"_local"][b]=choice
            for name in ("region","local"): masks[prefix+"_"+name][b]=True
    inputs={k:torch.as_tensor(arrays[k],device=device).unsqueeze(1) for k in ("observation","context","candidates","candidate_mask")}
    resets=torch.tensor([[i==0 or (s.identity,s.episode_id)!=(samples[i-1].identity,samples[i-1].episode_id)]
                         for i,s in enumerate(samples)],device=device)
    return {"inputs":inputs,"labels":{k:v[:,None] for k,v in labels.items()},
            "masks":{k:v[:,None] for k,v in masks.items()},"reset_mask":resets,"burn_in":min(8,max(len(samples)-1,0)),
            "source_ticks":torch.tensor([s.source_tick for s in samples],device=device),
            "duration_ticks":torch.tensor([s.duration_s*128 for s in samples],device=device)}

@dataclass(frozen=True)
class TrainingManifestV4:
    path: str
    checkpoint_path: str
    checkpoint_sha256: str
    purpose: str
    stage: str
    seed: int
    device: str
    optimizer_updates: int
    parameters_before: str
    parameters_after: str
    data_sha256: str
    dependencies: dict
    history: tuple
    smoke: bool
    qualified: bool = False

def _training_run_manifest(trainer,dataset,stage,config,seed,before,history,*,smoke):
    import uuid
    root=Path(config.data_root)/"training"/(stage+"-s"+str(seed)+"-"+uuid.uuid4().hex[:12])
    root.mkdir(parents=True,exist_ok=False); checkpoint=root/"checkpoint.pt"
    model=trainer.model if isinstance(trainer,GoalBcTrainerV4) else trainer.actor
    payload={"schema":"goal-checkpoint-v4","purpose":"test_only","stage":stage,"seed":seed,"abi":4,
             "model_state":model.state_dict(),"optimizer_state":trainer.optimizer.state_dict(),
             "optimizer_updates":trainer.updates,"data_sha256":dataset["sha256"],"dependencies":dataset.get("dependencies",{}),
             "training_config":config.raw.get("training",{}),"smoke":smoke,"qualified":False}
    if isinstance(trainer,GoalPpoTrainerV4): payload["critic_state"]=trainer.critic.state_dict()
    snapshot=training_snapshot_v4(trainer,hidden=getattr(trainer,"last_hidden",None))
    payload["rng_state"]=snapshot["rng_state"]; payload["hidden"]=snapshot["hidden"]
    torch.save(payload,checkpoint)
    path=root/"manifest.json"
    result=TrainingManifestV4(str(path),str(checkpoint),hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "test_only",stage,seed,str(trainer.device),trainer.updates,before,parameter_hash(model),dataset["sha256"],
        dict(dataset.get("dependencies",{})),tuple(history),smoke)
    path.write_text(json.dumps(asdict(result),sort_keys=True,allow_nan=False),encoding="utf-8")
    return result

def train_goal_bc(dataset,stage,config,*,device="cuda",seed=7,smoke_updates=0):
    if stage not in {"movement-bc","decision-bc"} or dataset.get("purpose")!="test_only":
        raise ValueError("explicit test_only BC dataset/stage required")
    if smoke_updates<0 or smoke_updates>200: raise ValueError("smoke budget exceeds 200 optimizer steps")
    kind=stage.split("-")[0]; trainer=GoalBcTrainerV4(kind,device=device,seed=seed)
    if kind=="decision" and not smoke_updates and not dataset.get("movement_gate_passed"):
        raise ValueError("decision learning requires a qualified frozen movement dependency")
    frozen=dataset.get("frozen_movement"); frozen_hash=parameter_hash(frozen) if frozen is not None else None
    if frozen is not None: frozen.requires_grad_(False)
    train=list(dataset["train"]); validation=list(dataset["validation"])
    if not train or not validation: raise ValueError("separate nonempty train/validation batches required")
    before=parameter_hash(trainer.model); history=[]; best=float("inf"); stale=0; best_state=None
    effective=1024 if kind=="movement" else 64
    for epoch in range(20):
        order=list(range(len(train))); random.Random(seed+epoch).shuffle(order)
        groups=_goal_bc_groups([train[index] for index in order],kind,effective,smoke=bool(smoke_updates))
        for group in groups:
            trainer.optimizer.zero_grad(set_to_none=True); losses=[]
            for batch in group:
                loss=trainer.loss(batch)
                if not torch.isfinite(loss): raise ValueError("nonfinite BC loss before update")
                (loss/len(group)).backward(); losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(trainer.model.parameters(),.5); trainer.optimizer.step(); trainer.updates+=1
            if not all(math.isfinite(x) for x in losses): raise ValueError("nonfinite BC update")
            history.append({"epoch":epoch,"update":trainer.updates,"train_loss":sum(losses)/len(losses),"microbatches":len(group)})
            if smoke_updates and trainer.updates>=smoke_updates: break
        with torch.no_grad(): val=sum(float(trainer.loss(b)) for b in validation)/len(validation)
        history.append({"epoch":epoch,"validation_loss":val})
        if not math.isfinite(val): raise ValueError("nonfinite validation loss")
        if val<best:
            best=val; stale=0; best_state={k:v.detach().clone() for k,v in trainer.model.state_dict().items()}
        else: stale+=1
        if (smoke_updates and trainer.updates>=smoke_updates) or stale>=3: break
    if best_state is not None and not smoke_updates: trainer.model.load_state_dict(best_state)
    if frozen is not None and parameter_hash(frozen)!=frozen_hash: raise RuntimeError("frozen movement changed")
    return _training_run_manifest(trainer,dataset,stage,config,seed,before,history,smoke=bool(smoke_updates))


def train_goal_ppo(rollouts,stage,config,frozen_dependencies,*,device="cuda",seed=7,actor=None,smoke_updates=0):
    if stage not in {"movement-ppo","decision-mappo"} or not 0<=smoke_updates<=200:
        raise ValueError("explicit PPO stage and bounded smoke required")
    kind=stage.split("-")[0]
    if kind=="decision" and not smoke_updates and not frozen_dependencies.get("movement_gate_passed"):
        raise ValueError("MAPPO requires a qualified frozen movement package")
    models={k:v for k,v in frozen_dependencies.items() if isinstance(v,nn.Module)}
    trainer=GoalPpoTrainerV4(kind,device=device,seed=seed,actor=actor,frozen_dependencies=models)
    before=parameter_hash(trainer.actor); history=[]; actions=0; lineage=[]
    limit=2000000 if kind=="movement" else 500000
    for original in rollouts:
        from .selfplay_worker import prepare_goal_rollout_v4
        original=prepare_goal_rollout_v4(original,smoke=bool(smoke_updates))
        if hasattr(original,"purpose"):
            if original.purpose!="test_only" or original.stage!=kind: raise ValueError("rollout purpose/stage mismatch")
            rollout={k:v for k,v in vars(original).items() if k not in {"purpose","stage"}}
        else:
            if original.get("purpose")!="test_only" or original.get("stage")!=kind: raise ValueError("rollout purpose/stage mismatch")
            rollout=dict(original)
        required={"inputs","sampled_action","behavior_log_prob","executed_action","override_mask",
                  "duration_ticks","rewards","behavior_values","terminated","truncated","reset_mask",
                  "critic_features","identities","opponent_version","dependencies"}
        if not required<=rollout.keys() or not rollout["identities"]: raise ValueError("incomplete V4 execution rollout")
        rollout=prepare_goal_advantages(rollout)
        number=rollout["behavior_log_prob"].numel()
        if actions+number>limit: raise ValueError("stage actual-action budget exhausted")
        actions+=number; lineage.append({"opponent":rollout["opponent_version"],"dependencies":rollout["dependencies"],"actual_actions":number})
        if kind=="movement":
            keys=("observation","goal_context","path_points","path_mask","feedback")
            rollout["inputs"]=tuple(rollout["inputs"][k].flatten(0,1) for k in keys)
            for k in ("sampled_action","executed_action","masks"):
                rollout[k]={head:value.flatten(0,1) for head,value in rollout[k].items()}
            for k in ("behavior_log_prob","override_mask","advantages","returns"): rollout[k]=rollout[k].flatten()
            rollout["critic_features"]=rollout["critic_features"].flatten(0,1)
            if any(mask[:,1:].any() for mask in rollout["masks"].values()):
                raise ValueError("PPO can credit only the actually sampled current horizon")
        valid=rollout["override_mask"]==0
        if valid.any():
            a=rollout["advantages"]; x=a[valid]
            rollout["advantages"]=(a-x.mean())/x.std(unbiased=False).clamp_min(1e-6)
        for _ in range(4):
            metrics=trainer.update(rollout,rehearsal_batch=rollout.get("bc_rehearsal"))
            history.append({**metrics,"actual_actions":actions})
            if metrics["approx_kl"]>.02 or (smoke_updates and trainer.updates>=smoke_updates): break
        if smoke_updates and trainer.updates>=smoke_updates: break
    if not history: raise ValueError("no actual PPO updates")
    history.append({"lineage":lineage,"actual_actions":actions,"frozen_hashes":trainer.frozen_hashes})
    data_sha=hashlib.sha256(json.dumps(lineage,sort_keys=True).encode()).hexdigest()
    dataset={"sha256":data_sha,"dependencies":{k:v for k,v in frozen_dependencies.items() if not isinstance(v,nn.Module)}}
    return _training_run_manifest(trainer,dataset,stage,config,seed,before,history,smoke=bool(smoke_updates))

def _decision_source_samples(values):
    from dataclasses import replace
    from .goal_dataset import validate_decision_events
    if any(s.decision_events is None for s in values):
        if any(s.decision_events is not None or s.masks.get("decision") for s in values):
            raise ValueError("decision BC requires recorded accepted decision evidence")
        return {}
    available={s.source_tick for s in values}; selected={}; previous=None; lineage=None
    for sample in values:
        events=validate_decision_events(sample.decision_events,sample.identity,sample.source_tick)
        for event in events:
            source=event["source_tick"]
            if source not in available: raise ValueError("recorded decision source observation is missing")
            if previous is not None:
                if source<=previous: raise ValueError("accepted decision sources must not go backwards")
                if source<previous+2: raise ValueError("accepted decision sources must increase at least two ticks")
            if event["previous_source_tick"]!=previous:
                raise ValueError("accepted decision history is incomplete")
            current_lineage=(event["generation"],event["revision"])
            if lineage is not None and current_lineage!=lineage:
                raise ValueError("decision generation/reset requires a separate episode")
            lineage=current_lineage
            intent=event["intent"]; labels={**intent,"silent":int(intent["silent"]),
                "engagement":int(intent["engagement"]=="visible_enemy"),
                "weapon":intent["weapon_select"]+1,"buy":max(0,intent["buy_action"]),
                "reload":int(intent["reload"]),"via_none":int(intent["via_anchor_key"] is not None),
                "look_none":int(intent["look_anchor_key"] is not None)}
            installed=event["installed_intent"]
            executed=(sample.task_id==event["task_id"] and installed==events[-1]["installed_intent"] and
                sample.goal.get("task")==installed["task"] and sample.goal.get("goal_key")==installed["goal_key"])
            masks={**sample.masks,"decision":bool(sample.masks.get("decision") and executed)}
            selected[source]=replace(sample,goal=labels,masks=masks,decision_source_tick=source,decision_events=(event,))
            previous=source
    sources=list(selected)
    if not sources: return {}
    index=0
    for sample in values:
        if sample.source_tick<sources[0]: continue
        while index+1<len(sources) and sources[index+1]<=sample.source_tick: index+=1
        first=selected[sources[index]]
        selected[sources[index]]=replace(first,override_mask=first.override_mask|sample.override_mask)
    return {source:replace(selected[source],duration_s=((
        sources[index+1] if index+1<len(sources) else values[-1].execute_tick)-source)/128)
        for index,source in enumerate(sources)}

def load_goal_training_data(manifest_path,graph,stage,*,device="cuda",utility_catalog=None):
    from .goal_dataset import DatasetManifestV4,load_goal_samples
    blob=Path(manifest_path).read_bytes(); raw=json.loads(blob)
    if raw.get("schema")!="goal-dataset-v4" or raw.get("purpose")!="test_only":
        raise ValueError("new test_only dataset manifest required")
    if raw.get("nav_graph_sha256")!=graph.sha256: raise ValueError("dataset/navigation lineage mismatch")
    manifest=DatasetManifestV4(str(manifest_path),hashlib.sha256(blob).hexdigest(),raw["sources_sha256"],raw["splits"],
                              raw["statistics"],tuple(raw["read_audit"]),raw["coverage"])
    kind=stage.split("-")[0]; result={"purpose":"test_only","sha256":manifest.sha256,
                                    "dependencies":{"nav_graph":graph.sha256,"source_manifest":manifest.sources_sha256}}
    for split in ("train","validation"):
        samples=load_goal_samples(manifest,split)
        batches=[]; episodes={}
        for s in samples: episodes.setdefault((s.identity,s.match_id,s.episode_id),[]).append(s)
        for values in episodes.values():
            task_history={}
            if kind=="movement":
                for start in range(0,len(values),8):
                    batches.append(collate_goal_samples(values[start:start+8],graph,kind,device=device,
                        utility_catalog=utility_catalog,task_history=task_history))
                continue
            labels=_decision_source_samples(values); sources=list(labels); raw_start=0
            for start in range(0,len(sources),40):
                boundary=sources[start+40] if start+40<len(sources) else values[-1].execute_tick
                raw_stop=raw_start
                while raw_stop<len(values) and values[raw_stop].source_tick<boundary: raw_stop+=1
                selected={source:labels[source] for source in sources[start:start+40]}
                batch=collate_goal_samples(values[raw_start:raw_stop],graph,kind,device=device,
                    utility_catalog=utility_catalog,task_history=task_history,decision_sources=selected)
                if batch is not None: batches.append(batch)
                raw_start=raw_stop
        result[split]=batches
    return result

def train_goal_cli(args,cfg):
    from .goal_navigation import load_nav_graph
    if args.manifest is None: raise ValueError("--manifest is required")
    if args.dry_run:
        print(json.dumps({"stage":args.stage,"purpose":"test_only","manifest":str(args.manifest)})); return 0
    if args.nav_graph is None or args.nav_graph_sha256 is None: raise ValueError("hash-bound --nav-graph is required")
    graph=load_nav_graph(args.nav_graph,args.nav_graph_sha256)
    if args.stage in {"movement-bc","decision-bc"}:
        data=load_goal_training_data(args.manifest,graph,args.stage,device=args.device)
        report=train_goal_bc(data,args.stage,cfg,device=args.device,seed=args.seed,smoke_updates=args.smoke_updates)
    else:
        raise ValueError("PPO requires sampled V4 rollouts from an authorized live collector")
    print(json.dumps(asdict(report),sort_keys=True)); return 0


def training_snapshot_v4(trainer,*,hidden=None):
    import copy
    model=trainer.model if isinstance(trainer,GoalBcTrainerV4) else trainer.actor
    rng={"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state().clone(),
         "cuda":torch.cuda.get_rng_state_all() if trainer.device.type=="cuda" else None}
    result={"schema":"goal-training-snapshot-v4","purpose":"test_only","stage":trainer.stage,
            "device":str(trainer.device),"updates":trainer.updates,"model_state":copy.deepcopy(model.state_dict()),
            "optimizer_state":copy.deepcopy(trainer.optimizer.state_dict()),"rng_state":rng,
            "hidden":copy.deepcopy(hidden),"frozen_hashes":dict(getattr(trainer,"frozen_hashes",{}))}
    if isinstance(trainer,GoalPpoTrainerV4): result["critic_state"]=copy.deepcopy(trainer.critic.state_dict())
    return result

def restore_training_v4(trainer,snapshot):
    import copy
    if (snapshot.get("schema")!="goal-training-snapshot-v4" or snapshot.get("purpose")!="test_only"
        or snapshot.get("stage")!=trainer.stage or snapshot.get("device")!=str(trainer.device)):
        raise ValueError("training snapshot schema/stage/backend mismatch")
    if snapshot["frozen_hashes"]!=getattr(trainer,"frozen_hashes",{}):
        raise ValueError("frozen dependency generation mismatch")
    model=trainer.model if isinstance(trainer,GoalBcTrainerV4) else trainer.actor
    model.load_state_dict(snapshot["model_state"]); trainer.optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer_state"]))
    if isinstance(trainer,GoalPpoTrainerV4): trainer.critic.load_state_dict(snapshot["critic_state"])
    trainer.updates=snapshot["updates"]; rng=snapshot["rng_state"]
    random.setstate(rng["python"]); np.random.set_state(rng["numpy"]); torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None: torch.cuda.set_rng_state_all(rng["cuda"])
    return copy.deepcopy(snapshot["hidden"])


def _slice_goal_bc_batch(batch,kind,start,count):
    result=dict(batch); stop=start+count
    if kind=="movement":
        result["inputs"]=tuple(v[start:stop] for v in batch["inputs"])
        for k in ("labels","masks"): result[k]={head:v[start:stop] for head,v in batch[k].items()}
    else:
        result["inputs"]={k:v[:,start:stop] for k,v in batch["inputs"].items()}
        for k in ("labels","masks"): result[k]={head:v[:,start:stop] for head,v in batch[k].items()}
        result["reset_mask"]=batch["reset_mask"][:,start:stop]
        if batch.get("initial_hidden") is not None: result["initial_hidden"]=batch["initial_hidden"][start:stop]
    return result

def _goal_bc_groups(batches,kind,effective,*,smoke=False):
    if smoke: return [[b] for b in batches]
    groups=[]; group=[]; count=0
    def add(batch):
        nonlocal group,count
        size=batch["inputs"][0].shape[0] if kind=="movement" else batch["inputs"]["observation"].shape[1]
        start=0
        while start<size:
            take=min(size-start,effective-count)
            group.append(_slice_goal_bc_batch(batch,kind,start,take)); start+=take; count+=take
            if count==effective: groups.append(group); group=[]; count=0
    for batch in batches: add(batch)
    if group:
        index=0
        while group:
            size=batches[index%len(batches)]["inputs"][0].shape[0] if kind=="movement" else batches[index%len(batches)]["inputs"]["observation"].shape[1]
            add(_slice_goal_bc_batch(batches[index%len(batches)],kind,0,min(size,effective-count))); index+=1
    return groups

