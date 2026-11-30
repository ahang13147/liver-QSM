"""Native-grid susceptibility inversion with separate tissue-support and field-noise heads."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VERSION = "tissue-noise-inversion-v1"
DIMS = (-3, -2, -1)
DEFAULT_WIDTHS = (16, 24, 40, 64)


@lru_cache(maxsize=3)
def kernel(shape, spacing, direction, device):
    kx, ky = [torch.fft.fftfreq(n, d=sp, device=device) for n, sp in zip(shape[:2], spacing)]
    kz = torch.fft.rfftfreq(shape[2], d=spacing[2], device=device)
    if shape[2] % 2 == 0:
        kz[-1] = -kz[-1]
    axes = [kx[:, None, None], ky[None, :, None], kz[None, None, :]]
    b = np.asarray(direction, dtype=float)
    b = b / np.linalg.norm(b)
    norm = sum(v.square() for v in axes)
    dot = sum(v * float(w) for v, w in zip(axes, b))
    nyq = sum((v * float(w)) * torch.isclose(v, v.new_tensor(-.5 / sp))
              for v, w, sp, n in zip(axes, b, spacing, shape) if n % 2 == 0)
    # Average the conjugate pair at even-grid Nyquist planes for an oblique B0.
    d = 1 / 3 - ((dot - nyq).square() + torch.as_tensor(nyq, device=device).square()) / norm.clamp_min(1e-18)
    return torch.where(norm > 0, d, 0.)


class NativeDipole:
    def __init__(self, field, spacing, b0):
        shape = field.shape[-3:]
        self.widths = [(n // 4, (n + 1) // 4) for n in shape]
        self.shape = tuple(n + l + r for n, (l, r) in zip(shape, self.widths))
        self.crop = (...,) + tuple(slice(l, l + n) for n, (l, _) in zip(shape, self.widths))
        self.pad = [i for pair in self.widths[::-1] for i in pair]
        self.d = kernel(self.shape, tuple(map(float, spacing)), tuple(map(float, b0)), str(field.device))

    def fft(self, x):
        return torch.fft.rfftn(F.pad(x.float(), self.pad), dim=DIMS)

    def ifft(self, y):
        return torch.fft.irfftn(y, s=self.shape, dim=DIMS)[self.crop]

    def forward(self, x):
        return self.ifft(self.fft(x) * self.d)

    def initial(self, field):
        y = self.fft(field) * self.d
        k2 = self.d.square()
        return self.ifft(y / (k2 + .008)), self.ifft(y / (k2 + .045))


class ContextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, groups=width), nn.GroupNorm(4, width),
            nn.Conv3d(width, width * 2, 1), nn.SiLU(), nn.Conv3d(width * 2, width, 1))

    def forward(self, x):
        return x + self.body(x)


class SignedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial = nn.Conv3d(width, width, 3, padding=1, groups=width, bias=False)
        self.mix = nn.Conv3d(width, width, 1, bias=False)

    def forward(self, x):
        return x + self.mix(torch.tanh(self.spatial(x)))


def upsample(x, target):
    return F.interpolate(x, size=target.shape[-3:], mode="trilinear", align_corners=False)


class TissueNoiseInversion(nn.Module):
    """Signed reconstruction features receive multiplicative observation context at four scales."""
    def __init__(self, widths=DEFAULT_WIDTHS):
        super().__init__()
        self.widths = tuple(widths)
        if len(self.widths) != 4 or any(v < 4 or v % 4 for v in self.widths):
            raise ValueError("Use four channel widths divisible by four")
        prev, nxt = self.widths[:-1], self.widths[1:]
        self.observation = nn.Conv3d(4, self.widths[0], 3, padding=1)
        self.context_down = nn.ModuleList(nn.Conv3d(a,b,3,stride=2,padding=1) for a,b in zip(prev,nxt))
        self.context_blocks = nn.ModuleList(ContextBlock(w) for w in self.widths)
        self.context_up = nn.ModuleList(nn.Conv3d(b,a,1) for a,b in zip(prev,nxt))
        self.context_fuse = nn.ModuleList(ContextBlock(a) for a in prev)
        self.tissue_head = nn.Conv3d(self.widths[0],1,1)
        self.sigma_head = nn.Conv3d(self.widths[0],1,1)
        self.signed_input = nn.Conv3d(3,self.widths[0],3,padding=1,bias=False)
        self.signed_down = nn.ModuleList(nn.Conv3d(a,b,3,stride=2,padding=1,bias=False) for a,b in zip(prev,nxt))
        self.signed_up = nn.ModuleList(nn.Conv3d(b,a,1,bias=False) for a,b in zip(prev,nxt))
        self.signed_blocks = nn.ModuleList(SignedBlock(w) for w in self.widths)
        self.signed_fuse = nn.ModuleList(SignedBlock(w) for w in prev)
        self.gates = nn.ModuleList(nn.Conv3d(w,w,1) for w in self.widths)
        self.correction = nn.Conv3d(self.widths[0],1,3,padding=1,bias=False)
        nn.init.normal_(self.correction.weight,std=.002)
        self.dc_step = nn.Parameter(torch.tensor(0.0))

    def forward(self, field, magnitude, mask, spacing, b0, auxiliary=False):
        m = mask.expand_as(field).float()
        field = field.float() * m
        op = NativeDipole(field, spacing, b0)
        fine, smooth = op.initial(field)
        rms = ((field.square()*m).sum(DIMS,keepdim=True)/m.sum(DIMS,keepdim=True).clamp_min(1)).clamp_min(0).sqrt()
        scale = (.04 + 2*rms).detach()
        local_count = F.avg_pool3d(m, 3, stride=1, padding=1)
        mean = F.avg_pool3d(field, 3, stride=1, padding=1) / local_count.clamp_min(1/27)
        detail = (field-mean).abs()
        mag = magnitude.expand_as(field).float().clamp(0,4)
        features = torch.cat([mag.log1p(), (field.abs()/scale).clamp_max(12),
                              torch.log1p(detail/.008).clamp_max(7), (rms/.10).expand_as(field).clamp_max(8)],1)*m
        mixed = field.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type=field.device.type, dtype=torch.bfloat16, enabled=mixed):
            c = self.context_blocks[0](self.observation(features))
            context = [c]
            for down, block in zip(self.context_down, self.context_blocks[1:]):
                context.append(block(down(context[-1])))
            for i in (2,1,0):
                context[i] = self.context_fuse[i](context[i]+upsample(self.context_up[i](context[i+1]),context[i]))
            logits = self.tissue_head(context[0]).float()
            sigma = .0003 + .012*F.softplus(self.sigma_head(context[0]).float())
            occupancy = torch.sigmoid(logits)
            confidence = 1 / (1 + (sigma / .018).square())
            base = confidence*fine + (1-confidence)*smooth
            x = self.signed_input(torch.cat([field, fine*m, smooth*m],1)/scale)
            levels = []
            for i, block in enumerate(self.signed_blocks):
                if i:
                    x = self.signed_down[i-1](x)
                x = block(x) * (.5 + torch.sigmoid(self.gates[i](context[i])))
                levels.append(x)
            for i in (2,1,0):
                x = self.signed_fuse[i](levels[i] + upsample(self.signed_up[i](x),levels[i]))
            prior = (base + (.25 + .75*occupancy)*scale*self.correction(x).float())*m
        # Only measurement noise changes the physical data weight. A susceptibility source
        # can generate a genuine field outside its own tissue boundary.
        residual = (op.forward(prior) - field)*m
        chi = (prior - 1.5*torch.sigmoid(self.dc_step)*op.forward((.1+.9*confidence)*residual))*m
        if auxiliary:
            return dict(chi=chi,tissue_logits=logits,sigma=sigma,residual=residual)
        return chi


def load_inference(checkpoint, device="cuda", *, return_aux=False):
    ck = torch.load(Path(checkpoint),map_location="cpu",weights_only=False)
    if ck.get("architecture") != VERSION:
        raise ValueError("Unexpected scratch-model architecture")
    model = TissueNoiseInversion(ck["widths"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    @torch.inference_mode()
    def predict(field, magnitude, mask, spacing, b0):
        f,g,m = [torch.as_tensor(np.ascontiguousarray(np.asarray(a).copy()),device=device,dtype=torch.float32)[None,None] for a in (field,magnitude,mask)]
        out = model(f,g,m,spacing,b0,auxiliary=return_aux)
        if return_aux:
            return {"chi":out["chi"][0,0].cpu().numpy(),"tissue":out["tissue_logits"][0,0].sigmoid().cpu().numpy(),
                    "sigma":out["sigma"][0,0].cpu().numpy()}
        return out[0,0].cpu().numpy()
    return predict

