"""Whole-volume, condition-cached clean-endpoint parameterization of CFM.

z(t)=(1-t)*(prior+noise)+t*chi. D predicts the clean endpoint; the actual
velocity is (D-z)/(1-t). Endpoint MSE is (1-t)^2-weighted velocity matching.
Sampling integrates this time-dependent velocity, with no spatial tiling.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, incoming, outgoing, embedding=96):
        super().__init__()
        self.conv1 = nn.Conv3d(incoming, outgoing, 3, padding=1, padding_mode='replicate')
        self.norm1 = nn.GroupNorm(4, outgoing)
        self.conv2 = nn.Conv3d(outgoing, outgoing, 3, padding=1, padding_mode='replicate')
        self.norm2 = nn.GroupNorm(4, outgoing)
        self.film = nn.Linear(embedding, 2*outgoing)
        self.skip = nn.Conv3d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, embedding):
        scale, shift = self.film(embedding).chunk(2, dim=1)
        h = self.norm1(self.conv1(x))
        h = F.silu(h*(1+.1*scale[...,None,None,None])+.1*shift[...,None,None,None])
        return F.silu((self.norm2(self.conv2(h))+self.skip(x))/math.sqrt(2))


class GlobalBlock(nn.Module):
    """Only 64 pooled tokens attend globally; native-grid features retain detail."""
    def __init__(self, channels):
        super().__init__()
        self.position = nn.Linear(3, channels)
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, 4, batch_first=True, dropout=0)
        self.ffnorm = nn.LayerNorm(channels)
        self.feedforward = nn.Sequential(nn.Linear(channels, 2*channels), nn.SiLU(), nn.Linear(2*channels, channels))
        self.output = nn.Conv3d(channels, channels, 1)

    def forward(self, x):
        shape = tuple(min(4, n) for n in x.shape[-3:])
        pooled = F.adaptive_avg_pool3d(x, shape)
        coordinates = torch.stack(torch.meshgrid(*[torch.linspace(-1,1,n,device=x.device,dtype=x.dtype)
                                                  for n in shape], indexing='ij'), dim=-1).reshape(1,-1,3)
        tokens = pooled.flatten(2).transpose(1,2)+self.position(coordinates)
        normalized = self.norm(tokens)
        tokens = tokens+self.attention(normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens+self.feedforward(self.ffnorm(tokens))
        context = tokens.transpose(1,2).reshape(x.shape[0],x.shape[1],*shape)
        return x+.1*self.output(F.interpolate(context,size=x.shape[-3:],mode='trilinear',align_corners=False))


class EndpointFlow(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.width = width
        widths = [width,2*width,4*width,6*width]
        self.condition_stem = nn.Sequential(nn.Conv3d(7,width,3,padding=1,padding_mode='replicate'),
                                             nn.GroupNorm(4,width),nn.SiLU())
        self.condition_down = nn.ModuleList([
            nn.Sequential(nn.Conv3d(widths[i],widths[i+1],3,stride=(2,2,1) if i==0 else 2,padding=1),
                          nn.GroupNorm(4,widths[i+1]),nn.SiLU()) for i in range(3)])
        # Spatial normalization cannot retain absolute ppm scale on its own.
        # Input-only global moments provide scale and offsets explicitly.
        self.condition_embedding = nn.Sequential(nn.Linear(20,96),nn.SiLU(),nn.Linear(96,96))
        self.time_embedding = nn.Sequential(nn.Linear(5,96),nn.SiLU(),nn.Linear(96,96))
        self.stem = Block(2,width)
        self.down = nn.ModuleList([nn.Conv3d(widths[i],widths[i+1],3,stride=(2,2,1) if i==0 else 2,padding=1)
                                   for i in range(3)])
        self.encoder = nn.ModuleList([Block(widths[i+1],widths[i+1]) for i in range(3)])
        self.global_block = GlobalBlock(widths[-1])
        self.decoder = nn.ModuleList([Block(widths[i+1]+widths[i],widths[i]) for i in reversed(range(3))])
        self.head = nn.Conv3d(width,1,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode_condition(self, condition, geometry):
        mask = condition[:,4:5].float()
        denominator = mask.sum((-3,-2,-1)).clamp_min(1)
        means = (condition.float()*mask).sum((-3,-2,-1))/denominator
        rms = ((condition.float().square()*mask).sum((-3,-2,-1))/denominator+1e-8).sqrt()
        embedding = self.condition_embedding(torch.cat([geometry.float(),means,rms],dim=1))
        features = [self.condition_stem(condition)]
        for down in self.condition_down:
            features.append(down(features[-1]))
        return features, embedding

    def forward(self, state, condition, time, geometry, cached=None):
        features, embedding = self.encode_condition(condition,geometry) if cached is None else cached
        t = time.reshape(-1,1).float()
        time_features = torch.cat([t,torch.sin(2*math.pi*t),torch.cos(2*math.pi*t),
                                   torch.sin(4*math.pi*t),torch.cos(4*math.pi*t)],dim=1)
        embedding = embedding+self.time_embedding(time_features)
        prior = condition[:,0:1]
        h = self.stem(torch.cat([state, state-prior],dim=1),embedding)+features[0]
        skips = [h]
        for i,(down,block) in enumerate(zip(self.down,self.encoder)):
            h = block(down(h)+features[i+1],embedding)
            skips.append(h)
        h = self.global_block(h)
        for block,skip in zip(self.decoder,reversed(skips[:-1])):
            h = block(torch.cat([F.interpolate(h,size=skip.shape[-3:],mode='trilinear',align_corners=False),skip],dim=1),embedding)
        return (prior.float()+self.head(h).float())*condition[:,4:5]


def make_noise(shape, mask, generator, sigma=.30, kind='multiscale'):
    white = torch.randn(shape,device=mask.device,generator=generator,dtype=torch.float32)
    if kind == 'white':
        return sigma*white*mask
    assert kind == 'multiscale'
    coarse_shape = tuple(max(2,math.ceil(n/24)) for n in shape[-3:])
    coarse = torch.randn((*shape[:-3],*coarse_shape),device=mask.device,generator=generator)
    smooth = F.interpolate(coarse,size=shape[-3:],mode='trilinear',align_corners=False)
    count = mask.sum((-3,-2,-1),keepdim=True).clamp_min(1)
    mean = (smooth*mask).sum((-3,-2,-1),keepdim=True)/count
    std = (((smooth-mean).square()*mask).sum((-3,-2,-1),keepdim=True)/count).sqrt().clamp_min(.01)
    smooth = (smooth-mean)/std
    offset = torch.randn((*shape[:-3],1,1,1),device=mask.device,generator=generator)
    return sigma*(math.sqrt(.5)*white+math.sqrt(.375)*smooth+math.sqrt(.125)*offset)*mask


def sample(model, condition, geometry, noise, nfe=4, solver='euler', return_path=False):
    """Actual network-evaluation budget, including Heun corrector evaluations."""
    assert nfe >= 1 and solver in ('euler','heun')
    if solver == 'heun':
        assert nfe % 2 == 1, 'Heun uses 2 evaluations per interior step plus one final Euler'
        steps = (nfe+1)//2
    else:
        steps = nfe
    state = (condition[:,0:1].float()+noise)*condition[:,4:5]
    cached = model.encode_condition(condition,geometry)
    path = [state] if return_path else None
    calls = 0
    for i in range(steps):
        t = i/steps
        next_t = (i+1)/steps
        time = torch.full((len(state),),t,device=state.device)
        endpoint = model(state,condition,time,geometry,cached)
        velocity = (endpoint-state)/(1-t)
        predictor = state+(next_t-t)*velocity
        calls += 1
        if solver == 'heun' and i+1 < steps:
            time_next = torch.full_like(time,next_t)
            endpoint_next = model(predictor,condition,time_next,geometry,cached)
            velocity_next = (endpoint_next-predictor)/(1-next_t)
            state = state+.5*(next_t-t)*(velocity+velocity_next)
            calls += 1
        else:
            state = predictor
        state = state*condition[:,4:5]
        if return_path:
            path.append(state)
    assert calls == nfe
    return (state,path) if return_path else state
