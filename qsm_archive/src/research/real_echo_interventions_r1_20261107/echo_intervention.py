"""Known field increments applied to observed complex input echoes only.

This generates paired measurements, not absolute susceptibility truth and
not independent noise realizations. The complex-signal convention is
exp(+i*2*pi*frequency_Hz*TE_seconds), matching the current fitting model.
"""
import numpy as np


def apply_field_increment(signal, echo_times_s, center_frequency_hz, delta_field_ppm):
    signal=np.asarray(signal)
    times=np.asarray(echo_times_s,dtype=np.float64)
    field=np.asarray(delta_field_ppm,dtype=np.float64)
    assert signal.ndim>=2 and np.iscomplexobj(signal)
    assert field.shape==signal.shape[:-1]
    assert times.ndim==1 and len(times)==signal.shape[-1]
    assert np.isfinite(times).all() and (times>0).all() and (np.diff(times)>0).all()
    assert np.isfinite(center_frequency_hz) and center_frequency_hz>0
    assert np.isfinite(signal).all() and np.isfinite(field).all()
    angle=2*np.pi*(float(center_frequency_hz)*1e-6)*field[...,None]*times
    result=(signal*np.exp(1j*angle)).astype(signal.dtype)
    assert np.isfinite(result).all()
    return result


def select_input_echoes(signal, echo_times_s, allowed=(0,1,2,4,5), heldout=3):
    """For already-loaded arrays. Raw-NIfTI workers must load allowed echoes only."""
    assert heldout not in allowed and len(set(allowed))==len(allowed)
    assert all(isinstance(i,int) and 0<=i<signal.shape[-1] for i in allowed)
    assert len(echo_times_s)==signal.shape[-1]
    return signal[...,list(allowed)].copy(),np.asarray(echo_times_s)[list(allowed)].copy()


def measurable_increment_diagnostic(delta_field_ppm, times_s, center_frequency_hz, magnitude, valid):
    """Describe signal phase response; does not assert clinical detectability."""
    field=np.asarray(delta_field_ppm,dtype=np.float64);times=np.asarray(times_s,dtype=np.float64)
    magnitude=np.asarray(magnitude,dtype=np.float64);valid=np.asarray(valid,dtype=bool)
    assert field.shape==valid.shape and magnitude.shape==field.shape+(len(times),) and valid.any()
    phase=2*np.pi*center_frequency_hz*1e-6*field[...,None]*times
    assert np.isfinite(field).all() and np.isfinite(magnitude).all() and (magnitude>=0).all()
    weights=np.square(magnitude[valid])
    unwrapped=phase[valid]
    relative_complex_change=2*np.abs(np.sin(unwrapped/2))
    return dict(field_rms_ppm=float(np.sqrt(np.mean(np.square(field[valid])))),
        unwrapped_phase_rms_rad=float(np.sqrt(np.mean(np.square(unwrapped)))),
        magnitude_weighted_relative_complex_change=float(np.sqrt(np.sum(weights*np.square(relative_complex_change))/max(1e-30,float(weights.sum())))),
        maximum_unwrapped_phase_rad=float(np.max(np.abs(unwrapped))),
        absolute_susceptibility_truth_available=False,independent_new_observation=False)
