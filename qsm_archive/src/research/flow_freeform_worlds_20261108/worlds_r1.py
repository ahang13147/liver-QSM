"""Revision 1: explicitly enforce declared support after smooth tapering. Original worlds.py is retained."""
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent/'snapshot'))
from freeform import coordinates, rotation, smooth_step, shape_field, normalized

TRAIN_FAMILIES = ('lobulated', 'crescent', 'bent_tube', 'multifocal')
HELDOUT_FAMILY = 'torus'


def primitive(xyz, center, scales, axes, family, phase, edge):
    if family in ['simple', 'lobulated', 'crescent', 'bent_tube']:
        return shape_field(xyz, center, scales, axes, family, phase, edge)
    if family == 'multifocal':
        values = []
        for shift, factor in [([-.55, 0, -.25], .55), ([.5, .2, .3], .45), ([0, -.65, .1], .35)]:
            position = center+(np.asarray(shift)*scales)@axes.T
            values.append(shape_field(xyz, position, scales*factor, axes, 'lobulated', phase, edge))
        return np.maximum.reduce(values)
    if family == 'torus':
        u = ((xyz-center)@axes)/scales
        distance = np.sqrt((np.sqrt(u[..., 0]**2+u[..., 1]**2)-.72)**2+(1.4*u[..., 2])**2)
        return smooth_step((.27-distance)*float(min(scales)), edge)
    raise ValueError(family)


def smooth_noise(rng, shape, spacing, length, body):
    value = ndi.gaussian_filter(rng.normal(size=shape), np.maximum(.55, length/spacing), mode='reflect')
    return (value-value[body].mean())/max(float(value[body].std()), 1e-8)


def world(seed, family, shape=(80, 96, 48), spacing=(1.2, 1.2, 2.4), b0=(0., 0., 1.)):
    assert family in (*TRAIN_FAMILIES, HELDOUT_FAMILY)
    shape = tuple(map(int, shape)); spacing = np.asarray(spacing, 'float64')
    b0 = np.array(b0, dtype='float64', copy=True); b0 /= np.linalg.norm(b0)
    assert len(shape) == 3 and min(shape) >= 16 and np.all(spacing > 0)
    rng = np.random.default_rng(seed)
    xyz = coordinates(shape, spacing); extent = (np.asarray(shape)-1)*spacing
    edge = float(max(spacing))
    power = rng.uniform(1.6, 4.5)
    support_scales = rng.uniform(.36, .43, 3)*extent
    support_center = rng.uniform(-.025, .025, 3)*extent
    u = (xyz-support_center)/support_scales
    radius = np.sum(abs(u)**power, -1)**(1/power)
    waviness = .04*np.sin(2.3*u[..., 0]+rng.uniform(-np.pi, np.pi))*np.cos(3*u[..., 2])
    taper = smooth_step((1-radius+waviness)*min(support_scales), edge)
    body = taper > 1e-6
    # The location of an artificial reference is randomized; it is not always
    # the left edge and is never provided to the network as susceptibility truth.
    reference_axis = int(rng.integers(3)); reference_sign = int(rng.choice([-1, 1]))
    reference = body & (reference_sign*u[..., reference_axis] > rng.uniform(.55, .68))
    assert reference.sum() >= 8
    background_level = float(rng.uniform(-.08, .35))
    base = np.full(shape, background_level)
    textures = []
    for length, amplitude in [(rng.uniform(12, 26), rng.uniform(.01, .05)),
                              (rng.uniform(3, 8), rng.uniform(.003, .025))]:
        base += amplitude*smooth_noise(rng, shape, spacing, length, body)
        textures.append(dict(length_mm=float(length), amplitude_ppm=float(amplitude)))
    ordinary = []
    for index in range(int(rng.integers(4, 8))):
        ordinary_family = TRAIN_FAMILIES[int(rng.integers(len(TRAIN_FAMILIES)))]
        center = rng.uniform(-.22, .22, 3)*extent
        scales = np.maximum(rng.uniform(.065, .17, 3)*extent, 2.*spacing)
        axes = rotation(rng); phase = rng.uniform(-np.pi, np.pi, 3)
        amplitude = float(rng.uniform(-.22, .75))
        base += amplitude*primitive(xyz, center, scales, axes, ordinary_family, phase, edge)
        ordinary.append(dict(index=index, family=ordinary_family, center_mm=center.tolist(),
                             scales_mm=scales.tolist(), amplitude_ppm=amplitude))
    base = (base*taper).astype('float32'); base[~body | reference] = 0
    # Background construction is independent of the requested target family.
    scale_multiplier = float(rng.uniform(.07, .15))
    scales = np.maximum(scale_multiplier*extent*rng.uniform(.75, 1.25, 3), 2.5*spacing)
    axes = rotation(rng); phase = rng.uniform(-np.pi, np.pi, 3)
    distance_body = ndi.distance_transform_edt(body, sampling=spacing)
    distance_reference = ndi.distance_transform_edt(~reference, sampling=spacing)
    candidates = np.argwhere(body & ~reference & (distance_body >= .75*min(scales)) &
                             (distance_reference >= 1.6*max(scales)))
    assert len(candidates), 'No resolved target placement: keep failure visible'
    center_index = candidates[int(rng.integers(len(candidates)))]
    center = (center_index-(np.asarray(shape)-1)/2)*spacing
    unmasked_target = primitive(xyz, center, scales, axes, family, phase, edge)
    target = unmasked_target*taper
    source_clipped_fraction = 1-float(target.sum())/max(float(unmasked_target.sum()), 1e-30)
    pre_reference_mass = float(target.sum())
    target[~body | reference] = 0
    reference_clipped_fraction = 1-float(target.sum())/max(pre_reference_mass, 1e-30)
    assert reference_clipped_fraction < .01, ('Reference truncation of target', reference_clipped_fraction)
    free = normalized(target)
    assert np.count_nonzero(free >= .5) >= 3, 'Target is unresolved on this grid'
    target_mass = float(free.astype('float64').sum())
    low, high = .18, 3.
    for _ in range(30):
        factor = (low+high)/2
        values = primitive(xyz, center, scales*factor, axes, 'simple', phase, edge)*taper
        values[~body | reference] = 0
        simple = normalized(values)
        if float(simple.astype('float64').sum()) < target_mass: low = factor
        else: high = factor
    mass_error = abs(float(simple.astype('float64').sum())-target_mass)/target_mass
    assert mass_error < 1e-5, mass_error
    # A proper scanner affine is provided, with the stated B0 direction in
    # voxel coordinates: R.T @ [0,0,1] == b0.
    trial = np.array([0., 1., 0.]) if abs(b0[1]) < .9 else np.array([1., 0., 0.])
    first = np.cross(trial, b0); first /= np.linalg.norm(first)
    second = np.cross(b0, first); orientation = np.stack([first, second, b0])
    affine = np.eye(4); affine[:3, :3] = orientation@np.diag(spacing)
    affine[:3, 3] = -affine[:3, :3]@((np.asarray(shape)-1)/2)
    assert np.allclose(orientation.T@np.array([0., 0., 1.]), b0, rtol=0, atol=1e-12)
    for value in [base, free, simple]:
        assert np.isfinite(value).all() and not value[~body | reference].any()
    return dict(base_chi_ppm=base, unit_freeform=free, unit_simple=simple, body=body,
                reference_region=reference, spacing_mm=spacing, b0=b0, affine=affine,
                metadata=dict(seed=int(seed), family=family, shape=list(shape), support_power=float(power),
                              support_scales_mm=support_scales.tolist(), support_center_mm=support_center.tolist(),
                              reference_axis=reference_axis, reference_sign=reference_sign,
                              background_level_ppm=background_level, textures=textures, ordinary_structures=ordinary,
                              target_center_index=center_index.tolist(), target_scales_mm=scales.tolist(),
                              target_rotation=axes.tolist(), target_phase=phase.tolist(),
                              relative_integrated_volume_mismatch=mass_error, reference_clipped_fraction=reference_clipped_fraction,
                              source_clipped_fraction=source_clipped_fraction,
                              target_core_voxels=int((free >= .5).sum()),
                              uses_anatomy=False, independent_patients=0, normal_means_no_added_target=True,
                              target_family_is_not_a_disease_label=True,
                              matched_peak_and_integrated_volume_only=True,
                              subvoxel_microstructure_or_voxel_integral_simulated=False))


def contrast(item, value, kind):
    assert kind in ['simple', 'freeform'] and np.isfinite(value)
    delta = np.float32(value)*item['unit_'+kind]
    chi = item['base_chi_ppm']+delta
    assert not chi[item['reference_region']].any()
    return chi.astype('float32'), delta
