"""Fit-free multi-echo representation; no integer phase unwrapping or chi labels.

The normalized outer product SS^H removes a common voxel phase. Together with
the signal norm it retains the echo vector up to that phase, away from zero.
It does not resolve frequency aliases or the QSM dipole null space.
"""
import math
import torch

def select_echoes(signal,echo_times_s,allowed=(0,1,2,4,5),heldout=3):
    """Already-loaded arrays only. NIfTI loaders must read allowed echoes directly."""
    assert signal.ndim==5 and signal.is_complex()
    assert heldout not in allowed and len(set(allowed))==len(allowed)
    assert all(isinstance(i,int) and 0<=i<signal.shape[1] for i in allowed)
    times=torch.as_tensor(echo_times_s,device=signal.device,dtype=torch.float32)
    if times.ndim==1:times=times[None].expand(signal.shape[0],-1)
    assert times.shape==signal.shape[:2]
    return signal[:,list(allowed)],times[:,list(allowed)]

def gram_features(signal,body,echo_times_s,center_frequency_hz,energy_floor=1e-8):
    """Return E^2 real Gram channels, log-RSS, and acquisition metadata.

    signal: complex B,E,X,Y,Z, normalized only from permitted input echoes.
    body: B,1,X,Y,Z boolean mask derived from input magnitude.
    metadata: B,2E+1: TE in ms, phase/ppm at each TE, frequency in MHz.
    Channel order: E real diagonals, then real/imag for i<j, then log1p(RSS).
    Values below energy_floor are attenuated, rather than amplified by division.
    """
    assert signal.ndim==5 and signal.is_complex()
    assert body.shape==(signal.shape[0],1,*signal.shape[2:])
    assert body.dtype==torch.bool and energy_floor>0
    assert torch.isfinite(signal.real).all() and torch.isfinite(signal.imag).all()
    times=torch.as_tensor(echo_times_s,device=signal.device,dtype=torch.float32)
    frequency=torch.as_tensor(center_frequency_hz,device=signal.device,dtype=torch.float32).reshape(-1)
    if times.ndim==1:times=times[None].expand(signal.shape[0],-1)
    if frequency.numel()==1:frequency=frequency.expand(signal.shape[0])
    assert times.shape==signal.shape[:2] and frequency.numel()==signal.shape[0]
    assert torch.isfinite(times).all() and (times>0).all() and (times[:,1:]>times[:,:-1]).all()
    assert torch.isfinite(frequency).all() and (frequency>0).all()
    signal=signal.to(torch.complex64)
    energy=signal.abs().square().sum(1,keepdim=True)
    denominator=energy.clamp_min(energy_floor)
    diagonal=signal.abs().square()/denominator
    channels=list(diagonal.unbind(1))
    for i in range(signal.shape[1]):
        for j in range(i+1,signal.shape[1]):
            pair=signal[:,i]*signal[:,j].conj()/denominator[:,0]
            channels.extend([pair.real,pair.imag])
    # vector_norm defines a zero subgradient at the all-zero echo vector;
    # sqrt(sum(abs(S)^2)) can instead produce 0*inf NaNs in its backward pass.
    rss=torch.linalg.vector_norm(signal,dim=1,keepdim=True)
    channels.append(torch.log1p(rss)[:,0])
    features=torch.stack(channels,1)*body
    phase_per_ppm=2*math.pi*frequency[:,None]*1e-6*times
    metadata=torch.cat([1000*times,phase_per_ppm,frequency[:,None]*1e-6],1)
    assert features.shape[1]==signal.shape[1]**2+1
    return features,metadata

def unpack_gram(features,echo_count):
    """Diagnostic inverse packing; feature tensor can include the RSS channel."""
    assert features.ndim==5 and features.shape[1]>=echo_count**2
    shape=(features.shape[0],echo_count,echo_count,*features.shape[2:])
    gram=torch.zeros(shape,device=features.device,dtype=torch.complex64)
    for i in range(echo_count):gram[:,i,i]=features[:,i]
    channel=echo_count
    for i in range(echo_count):
        for j in range(i+1,echo_count):
            pair=torch.complex(features[:,channel],features[:,channel+1]);channel+=2
            gram[:,i,j]=pair;gram[:,j,i]=pair.conj()
    return gram
