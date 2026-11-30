"""Frozen N00 reliability controls, coupled only through data consistency."""
from pathlib import Path
from types import MethodType
import hashlib, os, sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SR = Path(os.environ.get('QSM_SR_ROOT', ROOT.parent/'qsm_spatial_reliability_20261122'))
sys.path.insert(0, str(SR))
import model_lr as sr

ARMS = ('FNR01', 'FNR02', 'FNR03')
GPU = 'GPU-6bf7ec12-0c5c-d02c-583f-80ed0355853e'

def cuda_context():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU or torch.cuda.device_count() != 1:
        raise RuntimeError('This lane requires the designated second 5090 via its UUID')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def tissue_sigma(self, field, mag, mask, sigma):
    # A zero final layer produces unit relative reliability, including sigma=0.
    occupancy = F.avg_pool3d(mask, 5, stride=1, padding=2).clamp_min(1/125)
    mean_field = F.avg_pool3d(field*mask, 5, stride=1, padding=2) / occupancy
    detail = ((field-mean_field).abs()/sigma.clamp_min(.002)).clamp(max=8)*mask
    features = torch.cat([mag, detail, (sigma/.01).expand_as(field)], 1)
    relative = torch.exp(1.5*torch.tanh(self.head(features)))
    relative = (relative/sr.spatial_rms(relative, mask)).clamp(.35, 3.)
    return sigma*relative

def make(arm, device='cuda'):
    if arm not in ARMS:
        raise ValueError(arm)
    model = sr.load_model('fixed' if arm=='FNR01' else 'learned', device=device)
    model.parent.requires_grad_(False)
    model.parent.eval()
    if arm == 'FNR02':
        model.local_sigma = MethodType(tissue_sigma, model)
    return model

def state_digest(module):
    h=hashlib.sha256()
    for key,val in sorted(module.state_dict().items()):
        h.update(key.encode()); h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def restore(path, device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck['parent_checkpoint_sha256']!=sr.PARENT_SHA:
        raise ValueError('Incorrect N00 anchor')
    model=make(ck['arm'],device)
    if state_digest(model.parent)!=ck['parent_state_sha256']:
        raise ValueError('Parent tensor hash mismatch')
    if ck['arm']!='FNR01':
        model.head.load_state_dict(ck['head'])
    return model.eval()
