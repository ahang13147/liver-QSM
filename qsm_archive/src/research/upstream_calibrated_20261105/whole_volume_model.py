"""Compact whole-volume U-Net shared by direct and residual-flow experiments.

No patch or stride aggregation is used. Coarse features and physical metadata
condition the network; global field coupling remains in the physics operator.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self,cin,cout,embedding=64):
        super().__init__()
        self.c1=nn.Conv3d(cin,cout,3,padding=1,padding_mode='replicate')
        self.n1=nn.GroupNorm(4,cout)
        self.c2=nn.Conv3d(cout,cout,3,padding=1,padding_mode='replicate')
        self.n2=nn.GroupNorm(4,cout)
        self.film=nn.Linear(embedding,2*cout)
        self.skip=nn.Conv3d(cin,cout,1) if cin!=cout else nn.Identity()

    def forward(self,x,e):
        h=self.n1(self.c1(x));scale,shift=self.film(e).chunk(2,-1)
        h=F.silu(h*(1+.1*scale[:,:,None,None,None])+.1*shift[:,:,None,None,None])
        return F.silu(self.n2(self.c2(h))+self.skip(x))


class WholeVolumeNet(nn.Module):
    def __init__(self,condition_channels=7,width=12):
        super().__init__()
        self.embedding=nn.Sequential(nn.Linear(11,64),nn.SiLU(),nn.Linear(64,64))
        self.stem=Block(condition_channels+1,width)
        self.down1=nn.Conv3d(width,width*2,3,stride=(2,2,1),padding=1)
        self.encoder1=Block(width*2,width*2)
        self.down2=nn.Conv3d(width*2,width*4,3,stride=2,padding=1)
        self.encoder2=Block(width*4,width*4)
        self.global_context=nn.Sequential(nn.Linear(width*4,64),nn.SiLU(),nn.Linear(64,64))
        self.decoder1=Block(width*6,width*2)
        self.decoder0=Block(width*3,width)
        self.head=nn.Conv3d(width,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,state,condition,time,geometry):
        # geometry = log spacing_mm (3) and unit B0 direction (3).
        time=time.reshape(-1,1).to(condition.dtype)
        tf=torch.cat([time,torch.sin(2*math.pi*time),torch.cos(2*math.pi*time),
                      torch.sin(4*math.pi*time),torch.cos(4*math.pi*time)],-1)
        e=self.embedding(torch.cat([geometry,tf],-1))
        h0=self.stem(torch.cat([state,condition],1),e)
        h1=self.encoder1(self.down1(h0),e)
        h2=self.encoder2(self.down2(h1),e)
        e=e+self.global_context(h2.mean((-3,-2,-1)))
        h1=self.decoder1(torch.cat([F.interpolate(h2,size=h1.shape[-3:],mode='trilinear',align_corners=False),h1],1),e)
        h0=self.decoder0(torch.cat([F.interpolate(h1,size=h0.shape[-3:],mode='trilinear',align_corners=False),h0],1),e)
        return 4*torch.tanh(self.head(h0)/4)


def predict(model,condition,geometry,mode='direct',nfe=1,noise=None):
    prior=condition[:,0:1]
    if mode=='direct':
        assert nfe==1
        return (prior+model(prior,condition,torch.zeros(len(prior),device=prior.device),geometry))*condition[:,4:5]
    assert mode=='flow' and nfe in [1,2,4,8]
    state=prior.clone() if noise is None else prior+noise
    mask=condition[:,4:5]
    for step in range(nfe):
        time=torch.full((len(prior),),step/nfe,device=prior.device)
        state=(state+model(state,condition,time,geometry)/nfe)*mask
    return state
