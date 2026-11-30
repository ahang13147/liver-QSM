"""Input-only five-echo packet and strict acquisition-aware fitting loader."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from observation_adapter import inputs, ALLOWED
sys.path.insert(0,str(Path(__file__).resolve().parent/'snapshot'))
from echo_gram import gram_features

FIT_ALLOWLIST=('echo_signal.npy','input_support.npy','geometry.npy','acquisition.json')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack(raw,times,frequency,spacing,b0,scale=None,body=None):
    values,scale,body=inputs(raw,scale=scale,body=body)
    times=np.asarray(times,'float64')[list(ALLOWED)]
    spacing=np.asarray(spacing,'float64');b0=np.asarray(b0,'float64')
    assert spacing.shape==b0.shape==(3,) and np.all(spacing>0) and np.isclose(np.linalg.norm(b0),1.,rtol=0,atol=1e-12)
    with torch.no_grad():
        features,acquisition=gram_features(torch.from_numpy(np.moveaxis(values,-1,0).copy())[None],
                                          torch.from_numpy(body)[None,None],times,frequency)
    features=features[0].numpy();cached=features.astype('float16')
    error=float(abs(cached.astype('float32')-features).max())
    assert np.isfinite(cached).all() and error<.002
    geometry=np.concatenate([np.log(spacing),b0]).astype('float32')
    metadata=dict(echo_times_s=times.tolist(),center_frequency_hz=float(frequency),spacing_mm=spacing.tolist(),b0=b0.tolist(),
                  first_echo_scale=scale,shape=list(body.shape),echo_indices=list(ALLOWED),heldout_echo_used=False,
                  input_mask_source='First permitted echo magnitude, largest component and hole filling',
                  chi_or_target_mask_used=False,gram_float16_max_error=error)
    return dict(echo_signal=values,gram_features=cached,acquisition=acquisition[0].numpy(),input_support=body,geometry=geometry),metadata


def load_for_fit(folder,expected):
    """Only opens FIT_ALLOWLIST. Geometry and TE are read per case, not globals."""
    folder=Path(folder)
    for name in FIT_ALLOWLIST: assert sha(folder/name)==expected[name],name
    meta=json.loads((folder/'acquisition.json').read_bytes())
    assert meta['echo_indices']==list(ALLOWED) and not meta['heldout_echo_used']
    signal=np.load(folder/'echo_signal.npy',allow_pickle=False)
    body=np.load(folder/'input_support.npy',allow_pickle=False)
    geometry=np.load(folder/'geometry.npy',allow_pickle=False)
    times=np.asarray(meta['echo_times_s'],'float64');frequency=float(meta['center_frequency_hz'])
    spacing=np.asarray(meta['spacing_mm'],'float64');b0=np.asarray(meta['b0'],'float64');scale=float(meta['first_echo_scale'])
    assert signal.dtype==np.complex64 and body.dtype==bool and signal.shape==tuple(meta['shape'])+(5,)
    assert body.shape==signal.shape[:-1] and body.any() and np.isfinite(signal).all()
    assert times.shape==(5,) and np.all(np.diff(times)>0) and times[0]>0 and frequency>0 and np.isfinite(frequency)
    assert spacing.shape==b0.shape==(3,) and np.all(np.isfinite(spacing)) and np.all(spacing>0)
    assert np.isfinite(b0).all() and np.isclose(np.linalg.norm(b0),1.,rtol=0,atol=1e-12)
    assert scale>0 and np.isfinite(scale)
    assert np.array_equal(geometry,np.concatenate([np.log(spacing),b0]).astype('float32'))
    return dict(signal=(signal*scale).astype('complex64'),body=body,spacing=spacing,b0=b0,times=times,
                frequency=frequency,geometry=geometry,metadata=meta)
