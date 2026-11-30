"""Matched physical-initialization interventions with the registered GAB-ON tissue gate."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
S02 = HERE.parent / 'signal_floor_control'
PINS = {'scratch_model.py':'68eadf0108f4f5007bef27f658efae2384ea11a43a6b26a284cbb9c962d1997b',
        'scratch_data.py':'e83a3d3f08cb84320e2f340f4e5d80a1b60b18c3737be6e359a650aa0bd40781',
        'train_scratch.py':'3ba369296a6961ad216e86ffb2300cec462aed4464ec0bae83e2bacc4c0934d5'}
for name, expected in PINS.items():
    if hashlib.sha256((S02/name).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f'S02 dependency has changed: {name}')
sys.path.insert(0, str(S02))
from scratch_model import DEFAULT_WIDTHS, DIMS, NativeDipole, TissueNoiseInversion, upsample

VERSION = 'tissue-noise-initial-ablation-v1'
ARMS = ('reg', 'mix')
GAB = HERE.parent / 'gate_ablation_20261122'
GAB_VERSION = 'tissue-noise-gate-ablation-v1'
GAB_ON_SHA256 = '9c6706e4b60f349cfcf30c65d10f234a39043baeb8602381a7d4bb7792aa30c0'
GAB_MODEL_SHA256 = 'f31b603c9d000dd288386444927e145dc5fbf9f378b0dae1932fe1a4929bdc98'


class ReducedRidgeDipole(NativeDipole):
    """Halve both denominator coefficients. Fine and smooth also feed the signed CNN."""
    def initial(self, field):
        y = self.fft(field) * self.d
        k2 = self.d.square()
        return self.ifft(y / (k2 + .004)), self.ifft(y / (k2 + .0225))


class GateInversion(TissueNoiseInversion):
    def __init__(self, arm, widths=DEFAULT_WIDTHS):
        if arm not in (*ARMS, 'baseline'):
            raise ValueError(f'Unknown arm {arm}')
        super().__init__(widths)
        self.arm = arm

    def forward(self, field, magnitude, mask, spacing, b0, auxiliary=False, stages=False):
        m = mask.expand_as(field).float()
        field = field.float() * m
        operator = ReducedRidgeDipole if self.arm == 'reg' else NativeDipole
        op = operator(field, spacing, b0)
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
            initial_weight = confidence.sqrt() if self.arm == 'mix' else confidence
            base = initial_weight*fine + (1-initial_weight)*smooth
            x = self.signed_input(torch.cat([field, fine*m, smooth*m],1)/scale)
            levels = []
            for i, block in enumerate(self.signed_blocks):
                if i:
                    x = self.signed_down[i-1](x)
                x = block(x) * (.5 + torch.sigmoid(self.gates[i](context[i])))
                levels.append(x)
            for i in (2,1,0):
                x = self.signed_fuse[i](levels[i] + upsample(self.signed_up[i](x),levels[i]))
            multiplier = (.25 + .75*occupancy)
            prior = (base + multiplier*scale*self.correction(x).float())*m
        # Only measurement noise changes the physical data weight. A susceptibility source
        # can generate a genuine field outside its own tissue boundary.
        residual = (op.forward(prior) - field)*m
        chi = (prior - 1.5*torch.sigmoid(self.dc_step)*op.forward((.1+.9*confidence)*residual))*m
        if stages:
            result = {"initial": base * m, "prior": prior, "final": chi}
            if auxiliary:
                result.update(chi=chi, tissue_logits=logits, sigma=sigma, residual=residual)
            return result
        if auxiliary:
            return dict(chi=chi,tissue_logits=logits,sigma=sigma,residual=residual)
        return chi


def load_inference(checkpoint, device='cuda', *, return_aux=False, return_stages=False):
    ck = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
    if ck.get('arm') != ck['identity']['arm'] or ck['architecture'] != ck['identity']['architecture']:
        raise ValueError('Mismatched checkpoint identity')
    arm = ck['arm']
    if ck['architecture'] == GAB_VERSION and arm == 'on':
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != GAB_ON_SHA256:
            raise ValueError('Expected the registered final GAB-ON reference')
        arm = 'baseline'
    elif ck['architecture'] != VERSION or arm not in ARMS:
        raise ValueError('Unknown initial-ablation checkpoint')
    model = GateInversion(arm, ck['widths']).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(field, magnitude, mask, spacing, b0):
        f,g,m = [torch.as_tensor(np.ascontiguousarray(np.asarray(a).copy()),
                                 device=device,dtype=torch.float32)[None,None] for a in (field,magnitude,mask)]
        out = model(f,g,m,spacing,b0,auxiliary=return_aux,stages=return_stages)
        if not return_aux and not return_stages:
            return out[0,0].cpu().numpy()
        result = {name:out[name] for name in ('initial','prior','final')} if return_stages else {}
        if return_aux:
            result.update(chi=out['chi'], tissue=out['tissue_logits'].sigmoid(), sigma=out['sigma'])
        return {name:value[0,0].float().cpu().numpy() for name,value in result.items()}
    return predict
