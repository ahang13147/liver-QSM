"""Input-only approximate frequency-alias coordination, with explicit limits.

This adds a spatial-continuity assumption; equal-TE data alone do not identify
the integer branch. It does not change PDFF, R2*, or claim calibrated confidence.
"""
import time
import numpy as np
from skimage.restoration import unwrap_phase as _upstream_unwrap
import hashlib,importlib,threading
import skimage

_verified=None
_lock=threading.Lock()
def verify_implementation():
    global _verified
    if _verified is None:
        from pathlib import Path
        extension=importlib.import_module('skimage.restoration._unwrap_3d')
        actual=hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest()
        assert skimage.__version__=='0.25.2' and actual=='9c13e996500a1b8cc0e339a1516afa42e2201cecd5d4a6e3ab4165cc8ea693b7',('Unvalidated unwrap implementation',skimage.__version__,actual)
        _verified=dict(skimage=skimage.__version__,binary_sha256=actual,effective_c_seed=0,
            workaround='rng=None activates srand(0) in this exact affected binary',
            caller_contract='Sequential native audit process; no concurrent external C-rand consumers during unwrapping')
    return dict(_verified)

def unwrap_phase(image,wrap_around=False,rng=0):
    # scikit-image v0.25.2 _unwrap_3d.pyx has use_seed = seed is None.
    # Its C initializer calls srand(seed) only when use_seed is true.
    # Consequently rng=0 DOES NOT reset the C RNG; None resets it to 0.
    # This compatibility path is intentionally limited to the verified binary.
    # It does not identify the physically correct frequency branch.
    verify_implementation()
    assert image.ndim==3 and rng==0
    with _lock:
        return _upstream_unwrap(image,wrap_around=wrap_around,rng=None)



def echo_lattice(te):
    te=np.asarray(te,dtype='float64')
    assert te.ndim==1 and len(te)>=4 and np.all(np.diff(te)>0)
    diffs=np.diff(te);smallest=float(diffs.min())
    steps=np.rint(diffs/smallest).astype(int)
    assert steps.min()>=1
    dt=float(np.median(diffs/steps))
    deviation=float(np.max(abs(diffs-dt*steps)))
    if deviation>=2e-6:
        raise ValueError('Spatial alias correction requires a near-uniform echo lattice within 2 microseconds')
    return dt,dict(base_interval_s=dt,interval_multiples=steps.tolist(),
                   max_interval_deviation_s=deviation,exact_lattice=deviation<1e-10)


def correct(field_ppm,support,te,cf,minimum_changed_fraction=.005):
    start=time.perf_counter()
    field=np.asarray(field_ppm,dtype='float64');support=np.asarray(support,dtype=bool)
    assert field.shape==support.shape and field.ndim==3 and support.any()
    assert np.isfinite(field).all() and cf>0 and 0<=minimum_changed_fraction<=1
    dt,info=echo_lattice(te);period=1e6/(cf*dt)
    wrapped=np.ma.array(np.angle(np.exp(2j*np.pi*field/period)),mask=~support)
    candidate=unwrap_phase(wrapped,wrap_around=False,rng=0).filled(0)*period/(2*np.pi)
    k=np.zeros(field.shape,'int32')
    k[support]=np.rint((candidate[support]-field[support])/period).astype('int32')
    # Preserve the predominant global branch: the spatial task cannot identify
    # a uniform integer offset and should not call it a localized correction.
    global_shift=int(np.rint(np.median(k[support])))
    k[support]-=global_shift
    fraction=float(np.mean(k[support]!=0));apply=fraction>=minimum_changed_fraction
    if not apply:k.fill(0)
    result=(field+k*period).astype('float32')
    offsets=np.unique(k[support]);te=np.asarray(te,dtype='float64')
    phasor=np.exp(2j*np.pi*offsets[:,None]*(te[None,:]-te[0])/dt)
    info.update(alias_period_ppm=period,applied=apply,candidate_changed_fraction=fraction,
                minimum_changed_fraction=minimum_changed_fraction,removed_global_integer_shift=global_shift,
                maximum_compensated_phasor_change=float(abs(phasor-1).max()),
                integer_counts={str(int(i)):int(np.sum(k[support]==i)) for i in offsets},
                seconds=time.perf_counter()-start,absolute_alias_identified=False,
                inference_assumption='Spatial continuity over the complete input fitting support; no truth or heldout echo values used.')
    return result,k,info


def compensate_fitted(fitted,shift,te,cf):
    """Update an existing W/F fit without changing its amplitudes or R2*."""
    dt,_=echo_lattice(te)
    rotation=np.exp(-2j*np.pi*np.asarray(shift)*float(te[0])/dt)
    output=dict(fitted)
    output['field']=(np.asarray(fitted['field'])+shift/dt).astype('float32')
    for name in ['water','fat']:
        output[name]=(np.asarray(fitted[name])*rotation).astype('complex64')
    return output
