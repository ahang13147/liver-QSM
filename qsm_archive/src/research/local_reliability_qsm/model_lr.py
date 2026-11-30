"""N00 and local field-reliability ablations. Inputs are native-grid ppm field and magnitude."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(os.environ.get("QSM_LAB_BASE", Path.home() / "phantom/condflow_redesign_20261104"))
PARENT = BASE / "fieldmag_e1_continuation_20261113/runs/N_s26111251/ema_step0002000.pt"
PARENT_SHA = "d10f42765bf89e9e03f158f574e2e6dbb12bbb8c6e15334f99619273a7b5a21f"
ARMS = ("paired", "fixed", "learned")
DIMS = (-3, -2, -1)


def digest(filename):
    h = hashlib.sha256()
    with Path(filename).open("rb") as f:
        for block in iter(lambda: f.read(1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def spatial_rms(x, mask):
    return ((x.square() * mask).sum(DIMS, keepdim=True)
            / mask.sum(DIMS, keepdim=True).clamp_min(1)).clamp_min(1e-10).sqrt()


class LocalInversion(nn.Module):
    def __init__(self, parent, ops, arm):
        super().__init__()
        self.parent = parent
        self.ops = ops
        self.arm = arm
        if arm == "learned":
            self.head = nn.Sequential(nn.Conv3d(3, 8, 3, padding=1), nn.SiLU(),
                                      nn.Conv3d(8, 8, 3, padding=1), nn.SiLU(),
                                      nn.Conv3d(8, 1, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def local_sigma(self, field, mag, mask, sigma):
        # Magnitude-derived fixed proxy. Both maps retain the N00 global scale.
        relative = (mag.clamp_min(0) + 0.08).rsqrt()
        relative = (relative / spatial_rms(relative, mask)).clamp(.4, 2.5)
        if self.arm == "learned":
            occupancy = F.avg_pool3d(mask, 5, stride=1, padding=2).clamp_min(1/125)
            avg = F.avg_pool3d(field * mask, 5, stride=1, padding=2) / occupancy
            detail = ((field - avg).abs() / sigma.clamp_min(.002)).clamp(max=8) * mask
            inputs = torch.cat([mag, detail, (sigma / .01).expand_as(field)], 1)
            relative = relative * torch.exp(1.5 * torch.tanh(self.head(inputs)))
            relative = (relative / spatial_rms(relative, mask)).clamp(.35, 3.)
        return relative * sigma.clamp_min(1.e-4)

    def forward(self, field, mag, mask, spacing, b0, return_sigma=False):
        mask = mask.expand_as(field)
        if self.arm in ("baseline", "paired"):
            value = self.parent(torch.cat([field, mag], 1), mask, spacing, b0)
            return (value, None) if return_sigma else value
        p, ops = self.parent, self.ops
        sigma = ops.calibrated_sigma(field, mask)
        local = self.local_sigma(field, mag, mask, sigma)
        # Bound differential leverage; global variance already enters N00 initialization.
        floor = .003
        weight = ((sigma.square() + floor**2) / (local.square() + floor**2)).clamp(.25, 3.)
        count = mask.sum(DIMS, keepdim=True).clamp_min(1)
        mean = (field * mask).sum(DIMS, keepdim=True) / count
        variance = ((field - mean).square() * mask).sum(DIMS, keepdim=True) / count
        lam = (p.log_eta.exp().clamp(.25, 4) *
               (.005 + sigma.square() / ((variance - sigma.square()).clamp_min(0) / .1 + .001))).clamp(.005, .15)
        state = ops.tikhonov(field, spacing, b0, lam) * mask
        z = torch.zeros_like(field)
        cond = (sigma / .01).expand_as(field)
        anchor = p.net(torch.cat([z, z, z, mag, cond], 1))
        for _ in range(3):
            residual = (ops.torch_forward(state, spacing, b0) - field) * mask
            grad = ops.torch_forward(weight * residual, spacing, b0) * mask
            correction = p.net(torch.cat([state, grad, field, mag, cond], 1)) - anchor
            state = (state - F.softplus(p.log_alpha).clamp(max=3) * grad + correction) * mask
        return (state, local) if return_sigma else state


def load_model(arm, checkpoint=None, device="cuda"):
    if arm not in (*ARMS, "baseline"):
        raise ValueError(arm)
    if digest(PARENT) != PARENT_SHA:
        raise RuntimeError("EC1-N reference checkpoint changed")
    sys.path.insert(0, str(PARENT.parents[2]))
    import model_e1 as ops
    parent = ops.CalibratedUnrolled()
    parent.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=False)["model"])
    model = LocalInversion(parent, ops, arm)
    if checkpoint is not None:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck["arm"] != arm or ck["parent_sha256"] != PARENT_SHA:
            raise ValueError("Model arm or parent digest mismatch")
        model.load_state_dict(ck["model"])
    return model.to(device)


def load_inference(checkpoint=None, device="cuda"):
    arm = "baseline" if checkpoint is None else torch.load(
        checkpoint, map_location="cpu", weights_only=False)["arm"]
    model = load_model(arm, checkpoint, device).eval()

    @torch.inference_mode()
    def predict(field, mag, mask, spacing, b0):
        f, m, k = [torch.as_tensor(np.array(a, copy=True), dtype=torch.float32,
                                   device=device)[None, None] for a in (field, mag, mask)]
        return model(f, m, k, spacing, b0)[0, 0].cpu().numpy()

    return predict
