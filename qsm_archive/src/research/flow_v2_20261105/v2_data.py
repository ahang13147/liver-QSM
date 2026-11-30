import hashlib
import numpy as np
import torch
from v2_common import PACKETS
from v2_model import make_noise


def load_packet(row, device='cuda'):
    path = PACKETS/row['relative_folder']
    condition = torch.from_numpy(np.load(path/'matched.npy').astype('float32'))[None].to(device)
    truth = torch.from_numpy(np.load(path/'chi.npy').astype('float32'))[None,None].to(device)
    with np.load(path/'masks.npz') as loaded:
        masks = {k:torch.from_numpy(v.astype('float32'))[None,None].to(device) for k,v in loaded.items()}
    geometry = torch.from_numpy(np.load(path/'geometry.npy').astype('float32'))[None].to(device)
    return condition,truth,masks,geometry


def evaluation_noise(row, mask, sigma, kind):
    seed = int(hashlib.sha256(('v2-fixed-flow-'+row['case']).encode()).hexdigest()[:8],16)
    generator = torch.Generator(device=mask.device).manual_seed(seed)
    return make_noise(mask.shape,mask,generator,sigma,kind)
