"""Multi-echo nuisance synthesis for arbitrary world geometry and reference location."""
import numpy as np
from scipy import ndimage as ndi

FREQUENCIES_PPM = np.array([.90, 1.30, 1.60, 2.02, 2.24, 2.75, 4.20, 5.19, 5.29])-4.7
AMPLITUDES = np.array([8.8, 64.2, 5.8, 6.2, 5.8, .6, 3.9, 1., 3.7])/100
ALLOWED = (0, 1, 2, 4, 5)


def smooth(rng, shape, spacing, length):
    value = ndi.gaussian_filter(rng.normal(size=shape), np.maximum(.6, length/spacing), mode='reflect')
    return (value-value.mean())/max(float(value.std()), 1e-8)


def make_nuisance(body, reference, spacing, b0, times, frequency, r2_median, seed, snr=50., mismatch=False):
    """Only geometry/reference design and nuisance values enter; no chi or target mask."""
    body = np.asarray(body, bool); reference = np.asarray(reference, bool)
    spacing = np.asarray(spacing, 'float64'); b0 = np.array(b0, dtype='float64', copy=True); b0 /= np.linalg.norm(b0)
    times = np.asarray(times, 'float64')
    assert body.shape == reference.shape and reference.any() and not reference[~body].any()
    assert len(times) == 6 and np.all(np.diff(times) > 0) and times[0] > 0
    assert np.all(spacing > 0) and 5 <= r2_median <= 700 and frequency > 0 and snr > 0
    rng = np.random.default_rng(seed); shape = body.shape
    target_first = np.clip(.8*np.exp(.22*smooth(rng, shape, spacing, 16.)), .2, 1.8)*body
    pdff = np.clip(rng.uniform(.06, .32)+.06*smooth(rng, shape, spacing, 18.), .005, .55)
    pdff[reference] = rng.uniform(.93, .98); pdff *= body
    r2 = np.clip(r2_median+12*smooth(rng, shape, spacing, 14.), 5., 700.)
    r2[reference] = rng.uniform(25, 70)
    phase0 = .35*smooth(rng, shape, spacing, 24.)
    relative = .18*smooth(rng, shape, spacing, 20.) if mismatch else np.zeros(shape)
    water = (body*(1-pdff)*np.exp(1j*phase0)).astype('complex64')
    fat = (body*pdff*np.exp(1j*(phase0+relative))).astype('complex64')
    amps = AMPLITUDES.copy()
    if mismatch:
        amps *= rng.uniform(.8, 1.2, len(amps)); amps /= amps.sum()
    q = np.exp(2j*np.pi*times[:, None]*frequency*1e-6*FREQUENCIES_PPM[None, :])@amps
    clean = (water[..., None]+fat[..., None]*q)*np.exp(-r2[..., None]*times)
    if mismatch: clean *= np.exp(1j*.08*np.where(np.arange(6)%2, 1., -1.))
    first = abs(clean[..., 0]); requested = target_first/np.maximum(first, .05)
    gain = np.minimum(requested, 10.)
    clean *= gain[..., None]; water *= gain; fat *= gain
    sigma = float(np.percentile(abs(clean[..., 0])[body], 95))/snr if np.isfinite(snr) else 0.
    noise = (rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape))/np.sqrt(2)
    unshifted = (clean+sigma*noise).astype('complex64')
    xyz = np.stack(np.meshgrid(*[(np.arange(n)-(n-1)/2)*s for n, s in zip(shape, spacing)], indexing='ij'), -1)
    extent = (np.asarray(shape)-1)*spacing
    background = rng.uniform(-.25, .25)*np.ones(shape)
    background += sum(rng.uniform(-.08, .08)*xyz[..., i]/max(extent[i]/2, 1.) for i in range(3))
    source_locations = []
    for sign in [-1, 1]:
        center = rng.uniform(-.15, .15, 3)*extent; center[2] = sign*(extent[2]/2+rng.uniform(25, 55))
        displacement = xyz-center; distance2 = np.sum(displacement**2, -1)
        field = (3*np.sum(displacement*b0, -1)**2-distance2)/distance2**2.5
        field *= rng.uniform(-.1, .1)/max(float(abs(field[body]).max()), 1e-12)
        background += field; source_locations.append(center.tolist())
    return dict(unshifted_signal=unshifted, clean_unshifted_signal=clean.astype('complex64'),
                water=water, fat=fat, r2=r2.astype('float32'), pdff=pdff.astype('float32'),
                background_ppm=background.astype('float32'), times=times, frequency=float(frequency),
                b0=b0, sigma_complex=float(sigma),
                metadata=dict(seed=int(seed), snr=float(snr) if np.isfinite(snr) else None, r2_median_per_s=float(r2_median),
                              mismatch=bool(mismatch), source_locations_mm=source_locations, b0=b0.tolist(),
                              first_echo_calibration=dict(maximum_gain=10., denominator_floor=.05,
                                  clipped_gain_fraction=float(np.mean(requested[body] > 10)),
                                  target_mean_abs_error=float(np.mean(abs(abs(clean[..., 0])[body]-target_first[body])))),
                              paired_noise_is_correlated_by_phase_rotation=True, clinical_phase_sign_validated=False,
                              chi_or_anomaly_mask_used=False, reference_location_is_supplied_by_world_geometry=True))


def signal(nuisance, local_field_ppm):
    total = np.asarray(local_field_ppm, 'float64')+nuisance['background_ppm']
    assert total.shape == nuisance['unshifted_signal'].shape[:-1] and np.isfinite(total).all()
    phase = 2*np.pi*nuisance['frequency']*1e-6*total[..., None]*nuisance['times']
    return (nuisance['unshifted_signal']*np.exp(1j*phase)).astype('complex64')


def inputs(raw, scale=None, body=None):
    """Magnitude-only input support and five-echo normalization; excludes echo 3."""
    assert raw.shape[-1] == 6
    magnitude = abs(raw[..., 0])
    if body is None:
        labels, count = ndi.label(magnitude > .15*float(np.percentile(magnitude, 99)))
        assert count
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        body = ndi.binary_fill_holes(labels == sizes.argmax())
    if scale is None: scale = float(np.percentile(magnitude[body], 95))
    assert np.isfinite(scale) and scale > 0 and body.any()
    return (raw[..., list(ALLOWED)]/scale).astype('complex64'), float(scale), body
