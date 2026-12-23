"""Fixed goal-conditioned networks, without a neural reaction controller."""
from dataclasses import dataclass
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from .entity_tokens import TOKEN_COUNT, legal_entity_tokens
from .movement_model import LegalEntityMovementTransformer, MovementOutputV1

CONTEXT_WIDTH=32
GOAL_WIDTH=32
PATH_WIDTH=8
FEEDBACK_WIDTH=16
CANDIDATE_WIDTH=16
DECISION_HIDDEN=256

def encode_attention(encoder, hidden, valid):
    # Same single-head, post-norm equations in eager and ONNX; no batch union pruning.
    padding=~valid.unsqueeze(1)
    for layer in encoder.layers:
        attention=layer.self_attn
        q,k,v=F.linear(hidden,attention.in_proj_weight,attention.in_proj_bias).chunk(3,dim=-1)
        scores=torch.matmul(q,k.transpose(-2,-1))*(256**-0.5)
        p=torch.softmax(scores.masked_fill(padding,-1e9),dim=-1)
        hidden=layer.norm1(hidden+attention.out_proj(torch.matmul(p,v)))
        hidden=layer.norm2(hidden+layer.linear2(layer.activation(layer.linear1(hidden))))
    return hidden

def movement_output(model,pooled):
    batch=pooled.shape[0]
    move=model.move_head(pooled).reshape(batch,3,17)
    stance=model.stance_head(pooled).reshape(batch,3,3)
    jump=model.jump_head(pooled).reshape(batch,3,2)
    mp,sp,jp=torch.softmax(move,-1),torch.softmax(stance,-1),torch.softmax(jump,-1)
    plan=torch.cat((mp,sp,jp,1-mp[...,:1],mp.max(-1,keepdim=True).values,
                    torch.ones_like(mp[...,:1])),dim=-1).reshape(batch,75)
    return MovementOutputV1(move,stance,jump,plan)

class GoalMovementPolicyV4(LegalEntityMovementTransformer):
    def __init__(self):
        super().__init__()
        self.goal_projection=nn.Sequential(nn.Linear(32,256),nn.GELU(),nn.Linear(256,256))
        self.path_projection=nn.Sequential(nn.Linear(8,256),nn.GELU(),nn.Linear(256,256))
        self.feedback_projection=nn.Sequential(nn.Linear(16,256),nn.GELU(),nn.Linear(256,256))
        self.goal_slots=nn.Embedding(5,256)

    def forward(self,observation,goal_context,path_points,path_mask,feedback):
        if goal_context.shape[-1]!=32 or path_points.shape[1:]!=(3,8) or feedback.shape[-1]!=16:
            raise ValueError("v4 goal/path/feedback layout mismatch")
        tokens=legal_entity_tokens(observation)
        hidden=self._project_tokens(tokens.features,tokens.token_type)
        hidden=hidden+self.token_type_embedding(tokens.token_type).unsqueeze(0)+self.slot_embedding.weight.unsqueeze(0)
        extra=torch.cat((self.goal_projection(goal_context).unsqueeze(1),
                         self.path_projection(path_points),self.feedback_projection(feedback).unsqueeze(1)),dim=1)
        extra=extra+self.goal_slots.weight.unsqueeze(0)
        valid=torch.cat((tokens.valid_mask,torch.ones_like(path_mask[:,:1]),path_mask,
                         torch.ones_like(path_mask[:,:1])),dim=1)
        encoded=encode_attention(self.encoder,torch.cat((hidden,extra),dim=1),valid)
        return movement_output(self,self.output_norm(encoded[:,0]))

@dataclass
class DecisionOutputV4:
    command_logits: Tensor
    task_logits: Tensor
    region_logits: Tensor
    local_logits: Tensor
    via_region_logits: Tensor
    via_local_logits: Tensor
    look_region_logits: Tensor
    look_local_logits: Tensor
    silent_logits: Tensor
    engagement_logits: Tensor
    weapon_logits: Tensor
    buy_logits: Tensor
    reload_logits: Tensor
    next_hidden: Tensor
    value: Tensor
    via_none_logits: Tensor
    look_none_logits: Tensor

class GoalDecisionPolicyV4(nn.Module):
    def __init__(self):
        super().__init__()
        self.type_projections=nn.ModuleList([nn.Sequential(nn.Linear(32,256),nn.GELU(),nn.Linear(256,256)) for _ in range(6)])
        self.type_embedding=nn.Embedding(6,256)
        self.slots=nn.Embedding(TOKEN_COUNT+1,256)
        self.context_projection=nn.Sequential(nn.Linear(32,256),nn.GELU(),nn.Linear(256,256))
        layer=nn.TransformerEncoderLayer(256,1,1024,dropout=0.,activation="gelu",batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(256)
        self.gru=nn.GRUCell(256,256)
        self.candidate_projection=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,32))
        self.task_queries=nn.Linear(256,6*32)
        self.local_condition=nn.Linear(32,32)
        self.via_query=nn.Linear(256,32)
        self.look_query=nn.Linear(256,32)
        self.command_head=nn.Linear(256,3); self.task_head=nn.Linear(256,6)
        self.silent_head=nn.Linear(256,2); self.engagement_head=nn.Linear(256,2)
        self.weapon_head=nn.Linear(256,17); self.buy_head=nn.Linear(256,10)
        self.reload_head=nn.Linear(256,2); self.value_head=nn.Linear(256,1)
        self.via_none_head=nn.Linear(256,2); self.look_none_head=nn.Linear(256,2)

    def forward(self,observation,context,candidates,candidate_mask,hidden):
        if context.shape[-1]!=32 or candidates.shape[-1]!=16 or hidden.shape[-1]!=256:
            raise ValueError("v4 decision tensor layout mismatch")
        tokens=legal_entity_tokens(observation)
        boundaries=(0,1,10,26,42,43,TOKEN_COUNT)
        projected=torch.cat([p(tokens.features[:,boundaries[k]:boundaries[k+1]]) for k,p in enumerate(self.type_projections)],dim=1)
        projected=projected+self.type_embedding(tokens.token_type).unsqueeze(0)
        projected=torch.cat((projected,self.context_projection(context).unsqueeze(1)),dim=1)
        projected=projected+self.slots.weight.unsqueeze(0)
        valid=torch.cat((tokens.valid_mask,torch.ones_like(tokens.valid_mask[:,:1])),dim=1)
        pooled=self.norm(encode_attention(self.encoder,projected,valid)[:,0])
        next_hidden=self.gru(pooled,hidden)
        # One entity encoding produces all conditional distributions.
        emb=self.candidate_projection(candidates)
        regions=emb[:,:,0]; local=emb[:,:,1:]
        queries=self.task_queries(next_hidden).reshape(-1,6,32)
        region_logits=torch.einsum("btd,brd->btr",queries,regions)*(32**-0.5)
        conditioned=queries[:,:,None,:]+self.local_condition(regions)[:,None,:,:]
        local_logits=torch.einsum("btrd,brld->btrl",conditioned,local)*(32**-0.5)
        local_mask=candidate_mask[:,:,:,1:]
        region_mask=candidate_mask[:,:,:,0]&local_mask.any(dim=-1)
        region_logits=region_logits.masked_fill(~region_mask,-1e9)
        local_logits=local_logits.masked_fill(~local_mask,-1e9)
        available=region_mask.any(dim=-1)
        empty=~available.any(dim=-1)
        task=self.task_head(next_hidden).masked_fill(~available,-1e9)
        hold=torch.tensor([False,True,False,False,False,False],device=task.device)
        task=torch.where(empty[:,None],torch.where(hold,torch.zeros_like(task),torch.full_like(task,-1e9)),task)
        command=self.command_head(next_hidden)
        keep=torch.tensor([True,False,False],device=task.device)
        command=torch.where(empty[:,None],torch.where(keep,torch.zeros_like(command),torch.full_like(command,-1e9)),command)
        anchor_mask=(candidates[:,:,1:,0]>0.5)&local_mask.any(dim=1)
        def anchor_logits(query):
            regional=torch.einsum("bd,brd->br",query,regions)*(32**-0.5)
            loc=torch.einsum("brd,brld->brl",query[:,None,:]+self.local_condition(regions),local)*(32**-0.5)
            return regional.masked_fill(~anchor_mask.any(-1),-1e9),loc.masked_fill(~anchor_mask,-1e9)
        vr,vl=anchor_logits(self.via_query(next_hidden)); lr,ll=anchor_logits(self.look_query(next_hidden))
        return DecisionOutputV4(command,task,region_logits,local_logits,vr,vl,lr,ll,
                                self.silent_head(next_hidden),self.engagement_head(next_hidden),
                                self.weapon_head(next_hidden),self.buy_head(next_hidden),self.reload_head(next_hidden),
                                next_hidden,self.value_head(next_hidden).squeeze(-1),
                                self.via_none_head(next_hidden),self.look_none_head(next_hidden))
