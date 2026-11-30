"""Manufactured multi-echo observations, independent of susceptibility geometry."""
import numpy as np
from scipy import ndimage as ndi

# Same nine-peak spectrum as the established abdominal simulator.
FREQUENCIES_PPM = np.array([.90, 1.30, 1.60, 2.02, 2.24, 2.75, 4.20, 5.19, 5.29])-4.7
AMPLITUDES = np.array([8.8, 64.2, 5.8, 6.2, 5.8, .6, 3.9, 1., 3.7])/100
ALLOWED = (0, 1, 2, 4, 5)
HELDOUT = 3


def smooth(rng, shape, spacing, length):
    value = ndi.gaussian_filter(rng.normal(size=shape), np.maximum(.6, length/spacing), mode='reflect')
    return (value-value.mean())/max(float(value.std()), 1e-8)


def prepare_nuisance(body, spacing, seed, times, frequency, snr=50., mismatch=False):
    """No chi or anomaly mask is accepted. Reference geometry is an output."""
    body = np.asarray(body, bool)
    spacing = np.asarray(spacing, float)
    times = np.asarray(times, float)
    assert body.ndim == 3 and body.any() and len(times) == 6
    assert np.all(np.diff(times) > 0) and times[0] > 0 and frequency > 0 and snr > 0
    rng = np.random.default_rng(seed)
    xyz = np.stack(np.meshgrid(*[(np.arange(n)-(n-1)/2)*s for n, s in zip(body.shape, spacing)], indexing='ij'), -1)
    extent = (np.asarray(body.shape)-1)*spacing
    texture = smooth(rng, body.shape, spacing, 13.)
    m0 = np.clip(np.exp(.16*texture), .3, 2.)*body
    pdff = np.clip(.16+.10*smooth(rng, body.shape, spacing, 19.), .01, .45)
    # An artificial reference region is allowed; it is not a real organ label.
    reference = body & (xyz[..., 0] < -.29*extent[0])
    assert reference.sum() >= 8
    pdff[reference] = .95
    pdff *= body
    r2 = np.clip(90.+35*smooth(rng, body.shape, spacing, 16.), 10., 220.)
    r2[reference] = 45.
    phase0 = .35*smooth(rng, body.shape, spacing, 25.)
    relative = .18*smooth(rng, body.shape, spacing, 20.) if mismatch else np.zeros(body.shape)
    water = (m0*(1-pdff)*np.exp(1j*phase0)).astype('complex64')
    fat = (m0*pdff*np.exp(1j*(phase0+relative))).astype('complex64')
    spectrum = AMPLITUDES.copy()
    if mismatch:
        spectrum *= rng.uniform(.8, 1.2, len(spectrum))
        spectrum /= spectrum.sum()
    q = np.exp(2j*np.pi*times[:, None]*frequency*1e-6*FREQUENCIES_PPM[None, :])@spectrum
    clean = (water[..., None]+fat[..., None]*q)*np.exp(-r2[..., None]*times)
    if mismatch:
        clean *= np.exp(1j*.08*np.where(np.arange(6)%2, 1., -1.))
    sigma = float(np.percentile(abs(clean[..., 0])[body], 95))/snr if np.isfinite(snr) else 0.
    noise = (rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape))/np.sqrt(2)
    unshifted = (clean+sigma*noise).astype('complex64')
    # These sources are outside the entire source array. Their interior field is harmonic.
    b0 = np.array([.13, -.09, 1.]); b0 /= np.linalg.norm(b0)
    background = rng.uniform(-.25, .25)*np.ones(body.shape)
    background += sum(rng.uniform(-.08, .08)*xyz[..., i]/max(extent[i]/2, 1.) for i in range(3))
    locations = []
    for sign in [-1, 1]:
        center = rng.uniform(-.15, .15, 3)*extent
        center[2] = sign*(extent[2]/2+35.)
        displacement = xyz-center
        distance2 = np.sum(displacement**2, -1)
        field = (3*np.sum(displacement*b0, -1)**2-distance2)/distance2**2.5
        field *= rng.uniform(-.08, .08)/max(float(abs(field[body]).max()), 1e-12)
        background += field
        locations.append(center.tolist())
    return dict(unshifted_signal=unshifted, clean_unshifted_signal=clean.astype('complex64'),
                water=water, fat=fat, pdff=pdff.astype('float32'), r2=r2.astype('float32'),
                reference_region=reference, background_ppm=background.astype('float32'),
                times=times, frequency=float(frequency), sigma_complex=float(sigma),
                metadata=dict(seed=int(seed), snr=float(snr) if np.isfinite(snr) else None, mismatch=bool(mismatch),
                              spectrum_amplitudes=spectrum.tolist(), exterior_source_locations_mm=locations,
                              susceptibility_geometry_used=False, clinical_phase_sign_validated=False,
                              paired_noise_is_correlated_by_unit_phase_rotation=True))


def echo_signal(nuisance, total_field_ppm, clean=False):
    field = np.asarray(total_field_ppm)
    assert field.shape == nuisance['unshifted_signal'].shape[:-1] and np.isfinite(field).all()
    phase = 2*np.pi*nuisance['frequency']*1e-6*field[..., None]*nuisance['times']
    key = 'clean_unshifted_signal' if clean else 'unshifted_signal'
    return (nuisance[key]*np.exp(1j*phase)).astype('complex64')


def observed_mask(signal):
    """Magnitude-only segmentation of a single connected artificial sample."""
    magnitude = abs(signal[..., 0])
    mask = magnitude > .15*float(np.percentile(magnitude, 99))
    labels, count = ndi.label(mask)
    assert count > 0
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    return ndi.binary_fill_holes(labels == sizes.argmax())


def input_echoes(signal, body, scale=None):
    """Only permitted echoes contribute to normalization and returned inputs."""
    assert signal.shape[-1] == 6 and signal.shape[:-1] == body.shape and body.any()
    allowed = np.asarray(signal[..., list(ALLOWED)], dtype='complex64')
    if scale is None:
        scale = float(np.percentile(abs(allowed[..., 0])[body], 95))
    assert scale > 0 and np.isfinite(scale)
    return (allowed/scale).astype('complex64'), float(scale)
