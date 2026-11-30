"""Quality-first conditional-flow teacher prototype; not a validated reconstruction.

Two cached condition towers let measured echo relations complement the fitted
field/prior. The prior is an initialization, not a hard endpoint constraint.
"""
from pathlib import Path
import math,sys
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'flow_v2_20261105'))
from v2_model import Block


class GlobalContext(nn.Module):
    def __init__(self,channels,grid=(8,8,4)):
        super().__init__();self.grid=grid
        self.position=nn.Linear(3,channels);self.norm=nn.LayerNorm(channels)
        self.attention=nn.MultiheadAttention(channels,4,batch_first=True,dropout=0)
        self.ffnorm=nn.LayerNorm(channels)
        self.feedforward=nn.Sequential(nn.Linear(channels,2*channels),nn.SiLU(),nn.Linear(2*channels,channels))
        self.output=nn.Conv3d(channels,channels,1)
    def forward(self,x):
        shape=tuple(min(n,k) for n,k in zip(x.shape[-3:],self.grid))
        pooled=F.adaptive_avg_pool3d(x,shape)
        coordinates=torch.stack(torch.meshgrid(*[torch.linspace(-1,1,n,device=x.device,dtype=x.dtype) for n in shape],indexing='ij'),dim=-1).reshape(1,-1,3)
        tokens=pooled.flatten(2).transpose(1,2)+self.position(coordinates)
        h=self.norm(tokens);tokens=tokens+self.attention(h,h,h,need_weights=False)[0]
        tokens=tokens+self.feedforward(self.ffnorm(tokens))
        context=tokens.transpose(1,2).reshape(x.shape[0],x.shape[1],*shape)
        return x+.1*self.output(F.interpolate(context,size=x.shape[-3:],mode='trilinear',align_corners=False))


class QualityTeacher(nn.Module):
    def __init__(self,width=32,raw_channels=26,embedding=128,checkpoint_blocks=True,conditioning='hybrid'):
        super().__init__();assert width%4==0 and conditioning in ['field_only','hybrid']
        self.conditioning=conditioning;self.checkpoint_blocks=checkpoint_blocks;self.raw_channels=raw_channels
        widths=[width,2*width,4*width,6*width]
        self.field_stem=nn.Sequential(nn.Conv3d(7,width,1),nn.SiLU(),nn.Conv3d(width,width,3,padding=1,padding_mode='replicate'),nn.GroupNorm(4,width),nn.SiLU())
        self.raw_stem=nn.Sequential(nn.Conv3d(raw_channels,width,1),nn.SiLU(),nn.Conv3d(width,width,3,padding=1,padding_mode='replicate'),nn.GroupNorm(4,width),nn.SiLU())
        def downs():
            return nn.ModuleList([nn.Sequential(nn.Conv3d(widths[i],widths[i+1],3,stride=(2,2,1) if i==0 else 2,padding=1),nn.GroupNorm(4,widths[i+1]),nn.SiLU()) for i in range(3)])
        self.field_down=downs();self.raw_down=downs()
        self.fusion=nn.ModuleList([nn.Sequential(nn.Conv3d(2*w,w,1),nn.GroupNorm(4,w),nn.SiLU()) for w in widths])
        self.condition_embedding=nn.Sequential(nn.Linear(6+2*(7+raw_channels)+11,embedding),nn.SiLU(),nn.Linear(embedding,embedding))
        self.time_embedding=nn.Sequential(nn.Linear(5,embedding),nn.SiLU(),nn.Linear(embedding,embedding))
        self.stem=Block(2,width,embedding);self.stem_refine=Block(width,width,embedding)
        self.down=nn.ModuleList([nn.Conv3d(widths[i],widths[i+1],3,stride=(2,2,1) if i==0 else 2,padding=1) for i in range(3)])
        self.encoder=nn.ModuleList([nn.ModuleList([Block(w,w,embedding),Block(w,w,embedding)]) for w in widths[1:]])
        self.global_blocks=nn.ModuleList([GlobalContext(widths[-1]),GlobalContext(widths[-1])])
        self.decoder=nn.ModuleList([nn.ModuleList([Block(widths[i+1]+widths[i],widths[i],embedding),Block(widths[i],widths[i],embedding)]) for i in reversed(range(3))])
        self.head=nn.Conv3d(width,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def call(self,module,*args):
        if self.checkpoint_blocks and self.training and torch.is_grad_enabled():return checkpoint(module,*args,use_reentrant=False)
        return module(*args)

    def encode_condition(self,field,raw,body,geometry,acquisition):
        assert field.shape[1]==7 and raw.shape[1]==self.raw_channels
        assert field.shape[0]==raw.shape[0] and field.shape[-3:]==raw.shape[-3:]
        assert geometry.shape==(len(field),6) and acquisition.shape==(len(field),11)
        if self.conditioning=='field_only':raw=torch.zeros_like(raw)
        count=body.float().sum((-3,-2,-1)).clamp_min(1);means=[];rms=[]
        for source in [field,raw]:
            for channel in source.split(1,dim=1):
                x=channel.float();means.append((x*body).sum((-3,-2,-1))/count)
                rms.append(((x.square()*body).sum((-3,-2,-1))/count+1e-8).sqrt())
        scale=acquisition.new_tensor([10.]*10+[128.])
        embedding=self.condition_embedding(torch.cat([geometry.float(),*means,*rms,acquisition.float()/scale],dim=1))
        field_features=[self.call(self.field_stem,field)];raw_features=[self.call(self.raw_stem,raw)]
        for field_down,raw_down in zip(self.field_down,self.raw_down):
            field_features.append(self.call(field_down,field_features[-1]));raw_features.append(self.call(raw_down,raw_features[-1]))
        features=[self.call(fuse,torch.cat([a,b],dim=1)) for fuse,a,b in zip(self.fusion,field_features,raw_features)]
        return features,embedding

    def forward(self,state,field,raw,body,time,geometry,acquisition,cached=None):
        features,embedding=self.encode_condition(field,raw,body,geometry,acquisition) if cached is None else cached
        t=time.reshape(-1,1).float()
        embedding=embedding+self.time_embedding(torch.cat([t,torch.sin(2*math.pi*t),torch.cos(2*math.pi*t),torch.sin(4*math.pi*t),torch.cos(4*math.pi*t)],dim=1))
        prior=field[:,0:1].float()
        h=self.call(self.stem,torch.cat([state,state-prior],dim=1),embedding)+features[0]
        h=self.call(self.stem_refine,h,embedding);skips=[h]
        for i,(down,blocks) in enumerate(zip(self.down,self.encoder)):
            h=self.call(down,h)+features[i+1]
            for block in blocks:h=self.call(block,h,embedding)
            skips.append(h)
        for block in self.global_blocks:h=self.call(block,h)
        for blocks,skip in zip(self.decoder,reversed(skips[:-1])):
            h=torch.cat([F.interpolate(h,size=skip.shape[-3:],mode='trilinear',align_corners=False),skip],dim=1)
            for block in blocks:h=self.call(block,h,embedding)
        return (prior+self.head(h).float())*body


def boundary_mixture_time(uniform,boundary_fraction=.25):
    assert 0<=boundary_fraction<1
    return ((uniform-boundary_fraction)/(1-boundary_fraction)).clamp_min(0)


def sample_teacher(model,field,raw,body,geometry,acquisition,noise,nfe=31,solver='heun',cached=None,return_path=False):
    assert isinstance(nfe,int) and nfe>=1 and solver in ['euler','heun']
    if solver=='heun':assert nfe%2==1,'Two evaluations per interior Heun step and one terminal Euler evaluation'
    steps=(nfe+1)//2 if solver=='heun' else nfe
    state=(field[:,0:1].float()+noise.float())*body
    cached=model.encode_condition(field,raw,body,geometry,acquisition) if cached is None else cached
    path=[state] if return_path else None;calls=0
    for i in range(steps):
        t=i/steps;next_t=(i+1)/steps;time=torch.full((len(state),),t,device=state.device)
        endpoint=model(state,field,raw,body,time,geometry,acquisition,cached);calls+=1
        velocity=(endpoint-state)/(1-t);predictor=state+(next_t-t)*velocity
        if solver=='heun' and i+1<steps:
            endpoint_next=model(predictor,field,raw,body,torch.full_like(time,next_t),geometry,acquisition,cached);calls+=1
            velocity_next=(endpoint_next-predictor)/(1-next_t)
            state=state+.5*(next_t-t)*(velocity+velocity_next)
        else:state=predictor
        state=state*body
        if return_path:path.append(state)
    assert calls==nfe
    return (state,path) if return_path else state
