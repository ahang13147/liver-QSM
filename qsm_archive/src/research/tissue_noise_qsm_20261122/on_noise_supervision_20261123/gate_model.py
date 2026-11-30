"""Two training losses on an identical, archived GAB-ON forward model."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GAB = HERE.parent / 'gate_ablation_20261122'
RPS = HERE.parent / 'residual_supervision_20261123'
GAB_MODEL_SHA256 = 'f31b603c9d000dd288386444927e145dc5fbf9f378b0dae1932fe1a4929bdc98'
GAB_ON_SHA256 = '9c6706e4b60f349cfcf30c65d10f234a39043baeb8602381a7d4bb7792aa30c0'
RPS_MODEL_SHA256 = '43272a3c45606307e6938359752f5bee370be2556c4f1db556cc23d6643377fb'
RPS_DELTA_SHA256 = 'bafe5a8edca3ec03a1509f915da2c554270eb32a11deac24e94fc7d5bf6efdf9'


def archived_module(name, path, expected_sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(f'Archived implementation changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gab = archived_module('registered_gab', GAB / 'gate_model.py', GAB_MODEL_SHA256)
rps = archived_module('registered_rps', RPS / 'gate_model.py', RPS_MODEL_SHA256)
DEFAULT_WIDTHS, NativeDipole, PINS = gab.DEFAULT_WIDTHS, gab.NativeDipole, gab.PINS
VERSION = 'tissue-noise-on-adaptive-supervision-v1'
ARMS = ('signal','adaptive')


class GateInversion(gab.GateInversion):
    def __init__(self, arm, widths=DEFAULT_WIDTHS):
        if arm not in ARMS:
            raise ValueError(f'Unknown supervision arm {arm}')
        super().__init__('on', widths)
        self.training_arm = arm


def load_inference(checkpoint, device='cuda', *, return_aux=False, return_stages=False):
    path = Path(checkpoint)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    arm = ck['arm']
    if ck['architecture'] != VERSION:
        refs = {(gab.VERSION, 'on'): (GAB_ON_SHA256, gab), (rps.VERSION,'delta'): (RPS_DELTA_SHA256, rps)}
        ref = refs.get((ck['architecture'], arm))
        if ref is None or hashlib.sha256(path.read_bytes()).hexdigest() != ref[0]:
            raise ValueError('Unexpected archived reference')
        return ref[1].load_inference(path, device, return_aux=return_aux, return_stages=return_stages)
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
