"""Flow inverter C and the bounded field correction used in FC18."""
from pathlib import Path
import numpy as np
import math,torch
from torch import nn
from torch.nn import functional as F
from modules.config import load_model

CONFIG=Path(__file__).resolve().parent/'config/model_cond_v3.json'
def full_velocity(net,x,t,pos):
    """Same v4 blocks. Choose the high-resolution gate by decoder stage, not by pre-cat width.
    Original finest and second finest stages both entered at 128 channels. The old 64 gate was unused.
    Keep the old last-stage spectral logits as a constant offset + a trainable 32^3 correction."""
    from modules.unet3d import get_timestep_embedding
    emb=net.time_embed(get_timestep_embedding(t,net.block_out_channels[0]).to(x.dtype))+net.pos_proj(pos).to(x.dtype)
    h=net.conv_in(x); skips=[h]
    for down in net.down_blocks:
        h,res=down(hidden_states=h,temb=emb,context=None)
        skips.extend(res)
    h=net.middle_block(hidden_states=h,temb=emb,context=None)
    for j,up in enumerate(net.up_blocks):
        n=len(up.resnets);res=skips[-n:];skips=skips[:-n]
        if j==len(net.up_blocks)-1:
            assert h.shape[-3:]==x.shape[-3:] and h.shape[1]==128
            h=net.backbone_mod_64(h)
            def logit(q):return F.interpolate(q,size=h.shape[2:],mode='trilinear',align_corners=False)
            w=(logit(net.high_base)+logit(net.skip_mod_64.mask_param)).sigmoid()
            w=torch.fft.ifftshift(w,dim=(-3,-2,-1))
            def mod(q):
                axes=(-3,-2,-1)
                return torch.fft.ifftn(torch.fft.fftn(q.float(),dim=axes)*w,dim=axes).real.to(q.dtype)
            res=[mod(q) for q in res]
        elif h.shape[1]==128:
            h=net.backbone_mod_128(h)
            res=[net.skip_mod_128(q) for q in res]
        else:assert h.shape[1]==256
        h=up(hidden_states=h,res_hidden_states_list=res,temb=emb,context=None)
    assert not skips
    return net.out(h)


class Model(nn.Module):
    """Set parent only for v4 initialization when training C."""
    def __init__(self,parent=None):
        super().__init__()
        self.net=load_model(str(CONFIG))
        if parent is not None:
            self.net.load_state_dict(torch.load(parent,map_location='cpu',weights_only=True),strict=True)
        for key,param in self.net.named_parameters():
            if '.proj_attn.' in key or '.time_emb_proj.' in key:
                param.requires_grad_(False)
        self.net.register_buffer('high_base',self.net.skip_mod_128.mask_param.detach().clone())
        self.net.backbone_mod_64.load_state_dict(self.net.backbone_mod_128.state_dict())
    def forward(self,x,t,pos,space):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return full_velocity(self.net,x,t,pos).float()

def window(n,dev):
    p=torch.arange(n,device=dev,dtype=torch.float32)
    return torch.sin((torch.minimum(p+.5,n-.5-p)/16.).clamp(max=1.)*(math.pi/2))**2

def weight_xy(n,dev):
    a=window(n,dev)
    return (a[:,None]*a[None,:])[None,None,:,:,None]

def zero(layer):
    nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias);return layer

def conv(a,b,k=3,stride=1):return nn.Conv3d(a,b,k,stride,k//2)

class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.f=nn.Sequential(nn.GroupNorm(8,w),nn.SiLU(),conv(w,w),nn.GroupNorm(8,w),nn.SiLU(),conv(w,w))
    def forward(self,x):return x+self.f(x)

class Restore(nn.Module):
    def __init__(self):
        super().__init__()
        w=(32,64,128,256)
        self.enc=nn.ModuleList([nn.Sequential(conv(5 if not i else w[i-1],n,3,1 if i==0 else (2,2,1 if i<3 else 2)),Block(n),Block(n)) for i,n in enumerate(w)])
        self.dec=nn.ModuleList([nn.Sequential(conv(w[i+1]+w[i],w[i]),Block(w[i]),Block(w[i])) for i in (2,1,0)])
        self.out=zero(conv(32,1,1))
        self.native=nn.Sequential(conv(2,8),nn.SiLU(),conv(8,8,1),nn.SiLU(),zero(conv(8,1)))
    def forward(self,f,m,v):
        assert f.shape==m.shape and f.ndim==5
        # Fixed unit, no target or training-set scale at inference.
        native=torch.cat([f*m/.1,m],dim=1)
        small=F.adaptive_avg_pool3d(native,(64,64,40))
        vox=v[:,:,None,None,None].expand(-1,-1,*small.shape[-3:])/3.
        x=torch.cat((small,vox),1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            skips=[]
            for layer in self.enc:
                x=layer(x);skips.append(x)
            for layer,y in zip(self.dec,skips[-2::-1]):
                x=layer(torch.cat([F.interpolate(x,y.shape[-3:],mode='trilinear',align_corners=False),y],1))
            coarse=self.out(x);detail=self.native(native)
        err=F.interpolate(coarse.float(),f.shape[-3:],mode='trilinear',align_corners=False)+detail.float()
        return (f-.1*err)*m

LOW=.085
HIGH=.006
class Bounded(Restore):
    def __init__(self):
        super().__init__()
        self.gate=nn.Conv3d(3,1,1)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-1.)
    def forward(self,f,m,v,extra=False):
        f=f*m
        rms=((f.square().sum()/m.sum().clamp_min(1.)).sqrt()).detach()
        large=(1.35*rms).clamp(max=LOW);small=(.12*rms).clamp(max=HIGH)
        native=torch.cat([f/.1,m],1)
        a=F.adaptive_avg_pool3d(native,(64,64,40))
        x=torch.cat([a,v[:,:,None,None,None].expand(-1,-1,64,64,40)/3.],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            skips=[]
            for block in self.enc:
                x=block(x);skips.append(x)
            for block,y in zip(self.dec,skips[-2::-1]):
                x=block(torch.cat([F.interpolate(x,size=y.shape[-3:],mode='trilinear',align_corners=False),y],1))
            lo=self.out(x).float()*.1
            err=self.native(native).float()*.1
        # Smooth the predicted low-frequency bias only. No averaging of the bypass field.
        lo=F.avg_pool3d(lo,(3,3,1),1,(1,1,0),count_include_pad=False)
        lo=F.interpolate(large*torch.tanh(lo/large.clamp_min(1.e-6)),size=f.shape[-3:],mode='trilinear',align_corners=False)*m
        local=F.avg_pool3d(native,(3,3,1),1,(1,1,0))
        rough=(native[:,0:1]-local[:,0:1]/local[:,1:2].clamp_min(1.e-5)).abs()*m
        w=self.gate(torch.cat([rough,(f/.1).abs(),m],1)).sigmoid()
        hi=small*torch.tanh(err/small.clamp_min(1.e-6))*w*m
        y=(f-lo-hi)*m
        if extra:return y,lo,hi,w
        return y
