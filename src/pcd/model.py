"""Identity-aligned, UNO-inspired object/relation slot contact network."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .dataset import PAIRS

def mlp(n,d,out=None):
    return nn.Sequential(nn.Linear(n,d),nn.GELU(),nn.LayerNorm(d),nn.Linear(d,out or d))

class SlotAttention(nn.Module):
    def __init__(self,d,iters=2):
        super().__init__();self.iters=iters;self.scale=d**-.5
        self.norm_in=nn.LayerNorm(d);self.norm_q=nn.LayerNorm(d)
        self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,d,bias=False);self.v=nn.Linear(d,d,bias=False)
        self.gru=nn.GRUCell(d,d);self.ff=nn.Sequential(nn.LayerNorm(d),mlp(d,d*2,d))

    def forward(self,tokens,slots,token_mask,slot_mask=None,bias=None):
        inputs=self.norm_in(tokens);k=self.k(inputs);v=self.v(inputs)
        for _ in range(self.iters):
            prev=slots
            logits=torch.einsum('bnd,bld->bnl',self.q(self.norm_q(slots)),k)*self.scale
            if bias is not None:logits=logits+bias
            if slot_mask is not None:logits=logits.masked_fill(~slot_mask[:,:,None],-1e4)
            attn=logits.float().softmax(dim=1)*token_mask[:,None,:].float()
            attn=attn/(attn.sum(-1,keepdim=True)+1e-6)
            update=torch.einsum('bnl,bld->bnd',attn.to(v.dtype),v)
            slots=self.gru(update.reshape(-1,slots.shape[-1]),prev.reshape(-1,slots.shape[-1])).reshape_as(slots)
            slots=slots+self.ff(slots)
        return slots

class ContactUNO(nn.Module):
    def __init__(self,track_dim,dim=128,relations=32,background=4,modality_dropout=.15):
        super().__init__();self.dim=dim;self.background=background;self.modality_dropout=modality_dropout
        self.track=mlp(track_dim,dim);self.pose=mlp(51,dim);self.geometry=mlp(6,dim)
        self.visual=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,dim))
        self.object_base=nn.Parameter(torch.randn(1,1,dim)*.02)
        self.bg=nn.Parameter(torch.randn(1,background,dim)*.02)
        self.missing=nn.Parameter(torch.randn(1,1,dim)*.02)
        self.view_embed=nn.Parameter(torch.randn(1,1,2,1,dim)*.02)
        self.time_embed=nn.Parameter(torch.randn(1,21,1,1,dim)*.02)
        self.spatial=nn.Parameter(torch.randn(1,1,1,64,dim)*.02)
        self.object_slots=SlotAttention(dim)
        self.view_quality=nn.Linear(dim,1)
        self.temporal=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*3,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.relation_base=nn.Parameter(torch.randn(1,relations,dim)*.02)
        self.relation_slots=SlotAttention(dim)
        self.pair=mlp(dim*3+20,dim);self.ground=mlp(dim,dim)
        self.cross=nn.MultiheadAttention(dim,4,dropout=.1,batch_first=True)
        self.decode_norm=nn.LayerNorm(dim)
        self.pp_head=mlp(dim,dim,1);self.pg_head=mlp(dim,dim,1)
        self.register_buffer('pairs',torch.tensor(PAIRS,dtype=torch.long))
        yy,xx=torch.meshgrid((torch.arange(8)+.5)/8,(torch.arange(8)+.5)/8,indexing='ij')
        self.register_buffer('grid',torch.stack([xx.flatten(),yy.flatten()],dim=-1))

    def forward(self,batch):
        track=batch['tracking'];mask=batch['track_mask'];B,T,N,_=track.shape;V=2;D=self.dim
        vm=batch['video_mask'].clone();pm=batch['pose_mask']
        if self.training:
            keep=torch.rand(B,1,V,device=track.device)>self.modality_dropout
            vm=vm&keep
            # Some complete visual dropouts train the trajectory fallback path.
            vm=vm&(torch.rand(B,1,1,device=track.device)>.08)
        ts=self.track(track)*mask[:,:,:,None]
        p=batch['pose'].flatten(-2)
        ps=self.pose(p)*pm[:,:,:, :,None]
        geom=batch['geometry']
        gs=self.geometry(geom)*geom[...,5:6]
        seed=ts[:,:,None]+ps+gs+self.object_base
        q=seed.reshape(B*T*V,N,D)
        q=torch.cat([q,self.bg.expand(B*T*V,-1,-1)],dim=1)
        visual=self.visual(batch['tokens'])+self.spatial+self.view_embed+self.time_embed
        flat=visual.reshape(B*T*V,64,D)
        flat=torch.cat([flat,self.missing.expand(B*T*V,-1,-1)],1)
        token_mask=torch.cat([vm.reshape(-1,1).expand(-1,64),torch.ones(B*T*V,1,dtype=torch.bool,device=track.device)],1)
        slot_mask=torch.cat([mask[:,:,None].expand(-1,-1,V,-1).reshape(-1,N),torch.ones(B*T*V,self.background,dtype=torch.bool,device=track.device)],1)
        # Spatial identity prior from helmet location, widened toward the body.
        center=geom[...,:2].reshape(-1,N,2).clone();center[:,:,1]+=.10
        diff=self.grid[None,None]-center[:,:,None,:]
        bias=-(diff[...,0]**2/.25**2+diff[...,1]**2/.35**2)*.35
        bias=bias*geom[...,5].reshape(-1,N,1)
        bias=F.pad(bias,(0,1,0,self.background))
        obj=self.object_slots(flat,q,token_mask,slot_mask,bias)[:,:N].reshape(B,T,V,N,D)
        quality=geom[...,5]+batch['pose'][...,2].mean(-1)*pm.float()+.1
        logits=self.view_quality(obj).squeeze(-1)+quality.log()
        logits=logits.masked_fill(~vm[:,:,:,None],-1e4)
        weights=logits.float().softmax(2)*vm[:,:,:,None]
        weights=weights/(weights.sum(2,keepdim=True)+1e-6)
        fused=(obj*weights[:,:,:,:,None]).sum(2)+ts
        fused=fused+self.time_embed[:,:,0,0,:][:,:,None]
        temp=fused.permute(0,2,1,3).reshape(B*N,T,D)
        tm=mask.permute(0,2,1).reshape(B*N,T)
        safe=tm.clone();safe[:,0]|=~safe.any(1)
        encoded=self.temporal(temp,src_key_padding_mask=~safe).reshape(B,N,T,D).permute(0,2,1,3)
        encoded=encoded*mask[:,:,:,None]
        # Relation slots read spatial patches and temporally encoded object slots.
        rel_tokens=torch.cat([visual.reshape(B,-1,D),encoded.reshape(B,-1,D),self.missing.expand(B,-1,-1)],1)
        rel_mask=torch.cat([vm[:,:,:,None].expand(-1,-1,-1,64).reshape(B,-1),mask.reshape(B,-1),torch.ones(B,1,dtype=torch.bool,device=track.device)],1)
        z=self.relation_slots(rel_tokens,self.relation_base.expand(B,-1,-1),rel_mask)
        center_obj=encoded[:,T//2]
        a,b=center_obj[:,self.pairs[:,0]],center_obj[:,self.pairs[:,1]]
        pp=self.pair(torch.cat([a+b,(a-b).abs(),a*b,batch['relative']],-1))
        pg=self.ground(center_obj)
        queries=torch.cat([pp,pg],1)
        context,_=self.cross(queries,z,z,need_weights=False)
        decoded=self.decode_norm(queries+context)
        return self.pp_head(decoded[:,:len(PAIRS)]).squeeze(-1),self.pg_head(decoded[:,len(PAIRS):]).squeeze(-1)

def contact_loss(outputs,batch):
    total=0
    for logits,name,weight in zip(outputs,('pp','pg'),(20.,8.)):
        valid=batch[name+'_mask']
        losses=F.binary_cross_entropy_with_logits(logits.float(),batch[name+'_y'],pos_weight=logits.new_tensor(weight).float(),reduction='none')
        total=total+(losses*valid).sum()/valid.sum().clamp_min(1)
    return total
