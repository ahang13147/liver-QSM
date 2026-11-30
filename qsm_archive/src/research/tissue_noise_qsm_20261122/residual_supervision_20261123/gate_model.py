"""Two training losses on an identical, archived PIA-MIX forward model."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PIA = HERE.parent / 'initial_ablation_20261123'
PIA_MODEL_SHA256 = '2d3f37e645f763bdc8aa9f3216b5ae21bea38c91607a54606e6bcf1ec6cebe82'
PIA_MIX_SHA256 = '8ae29c24c5bdb868e8f42d774eb04d0b61b6219320052838f20a46e9ece071e4'
model_path = PIA / 'gate_model.py'
if hashlib.sha256(model_path.read_bytes()).hexdigest() != PIA_MODEL_SHA256:
    raise RuntimeError('The PIA forward model has changed')
spec = importlib.util.spec_from_file_location('registered_pia_forward', model_path)
pia = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pia)
GAB, GAB_ON_SHA256, PINS = pia.GAB, pia.GAB_ON_SHA256, pia.PINS
DEFAULT_WIDTHS, NativeDipole = pia.DEFAULT_WIDTHS, pia.NativeDipole
VERSION = 'tissue-noise-mix-residual-supervision-v1'
ARMS = ('delta','repeat')


class GateInversion(pia.GateInversion):
    def __init__(self, arm, widths=DEFAULT_WIDTHS):
        if arm not in ARMS:
            raise ValueError(f'Unknown supervision arm {arm}')
        super().__init__('mix', widths)
        self.training_arm = arm


def load_inference(checkpoint, device='cuda', *, return_aux=False, return_stages=False):
    path = Path(checkpoint)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    arm = ck['arm']
    if ck['architecture'] != VERSION:
        expected = {(pia.GAB_VERSION, 'on'): GAB_ON_SHA256, (pia.VERSION,'mix'): PIA_MIX_SHA256}
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get((ck['architecture'],arm)):
            raise ValueError('Unexpected archived reference')
        return pia.load_inference(path, device, return_aux=return_aux, return_stages=return_stages)
    if (arm, VERSION) != (ck['identity']['arm'], ck['identity']['architecture']):
        raise ValueError('Checkpoint and run identity disagree')
    model = GateInversion(arm, ck['widths']).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(field, magnitude, mask, spacing, b0):
        f, g, m = [torch.as_tensor(np.ascontiguousarray(np.asarray(a).copy()),
                                  device=device, dtype=torch.float32)[None,None] for a in (field,magnitude,mask)]
        out = model(f,g,m,spacing,b0,auxiliary=return_aux,stages=return_stages)
        if not return_aux and not return_stages:
            return out[0,0].cpu().numpy()
        result = {name:out[name] for name in ('initial','prior','final')} if return_stages else {}
        if return_aux:
            result.update(chi=out['chi'], tissue=out['tissue_logits'].sigmoid(), sigma=out['sigma'])
        return {name:value[0,0].float().cpu().numpy() for name,value in result.items()}
    return predict
