"""Stateless paired augmentation choices; validation uses the original loader."""
import numpy as np
import torch
from v2_common import ROOT,read,digest
from v2_data import load_packet

_mapping=None


def load_manifest():
    global _mapping
    if _mapping is None:
        original=read(ROOT/'learning_manifest.json')
        augmented=read(ROOT/'counterfactual_manifest.json')
        audit=read(ROOT/'counterfactual_independent_audit.json')
        assert augmented['state']=='complete' and augmented['packets']==312
        assert audit['state']=='complete' and audit['checked_packets']==312
        assert audit['manifest_sha256']==digest(ROOT/'counterfactual_manifest.json')
        sources={r['case']:r for r in original['train']}
        validation_patients={r['patient_key'] for r in original['validation']}
        _mapping={}
        for row in augmented['records']:
            assert row['split']=='train' and row['base_case'] in sources
            source=sources[row['base_case']]
            assert row['patient_key']==source['patient_key'] and row['patient_key'] not in validation_patients
            assert row['shape']==source['shape'] and row['spacing_mm']==source['spacing_mm'] and row['b0']==source['b0']
            _mapping[(row['base_case'],row['variant'])]=row
        assert set(_mapping)=={(case,variant) for case in sources for variant in range(3)}
    return _mapping


def choose_variant(update,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,update,170511]))
    return None if rng.random()<.5 else int(rng.integers(3))


def load_training_packet(row,update,seed,device='cuda'):
    variant=choose_variant(update,seed)
    if variant is None: return load_packet(row,device)
    selected=load_manifest()[(row['case'],variant)]
    path=ROOT/'data/counterfactual_packets'/selected['relative_folder']
    condition=torch.from_numpy(np.load(path/'matched.npy').astype('float32'))[None].to(device)
    truth=torch.from_numpy(np.load(path/'chi.npy').astype('float32'))[None,None].to(device)
    with np.load(path/'masks.npz') as loaded:
        masks={k:torch.from_numpy(v.astype('float32'))[None,None].to(device) for k,v in loaded.items()}
    geometry=torch.from_numpy(np.load(path/'geometry.npy').astype('float32'))[None].to(device)
    return condition,truth,masks,geometry
