"""Non-anatomical 3-D susceptibility scenes, with matched contrast interventions."""
import numpy as np
from scipy import ndimage as ndi

FAMILIES = ('lobulated', 'crescent', 'bent_tube')


def smooth_step(level, width):
    value = np.clip(.5+level/float(width), 0., 1.)
    return value*value*(3-2*value)


def coordinates(shape, spacing):
    return np.stack(np.meshgrid(*[(np.arange(n)-(n-1)/2)*s for n,s in zip(shape,spacing)], indexing='ij'), -1)


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(q)<0: q[:,0] *= -1
    return q


def normalized(values):
    peak = float(values.max())
    assert peak > 0, 'Unresolved shape; preserve failure instead of silently substituting a sphere'
    return (values/peak).astype('float32')


def shape_field(xyz, center, scales, axes, family, phase, edge_mm):
    u = ((xyz-np.asarray(center))@axes)/np.asarray(scales)
    radius = np.sqrt(np.sum(u*u,axis=-1)); unit_mm = float(min(scales))
    if family == 'simple':
        level = (1-radius)*unit_mm
        return smooth_step(level,edge_mm)
    perturbation = .18*np.sin(3*u[...,0]+phase[0])*np.cos(2*u[...,1]+phase[1]) + .13*np.sin(4*u[...,2]+phase[2])
    outer = smooth_step((1-radius+perturbation)*unit_mm,edge_mm)
    if family == 'lobulated': return outer
    if family == 'crescent':
        inner_u = (u-np.array([.32,.08,.1]))/np.array([.9,.8,.84])
        inner = smooth_step((1-np.linalg.norm(inner_u,axis=-1))*unit_mm,edge_mm)
        return outer*(1-inner)
    if family == 'bent_tube':
        minimum = np.full(radius.shape,np.inf)
        t = np.linspace(-1.15,1.15,25)
        curve = np.stack([t,.5*np.sin(2.2*t+phase[0]),.3*np.sin(3*t+phase[1])],-1)*np.asarray(scales)
        v = u*np.asarray(scales)
        for a,b in zip(curve[:-1],curve[1:]):
            direction=b-a;fraction=np.clip(np.sum((v-a)*direction,axis=-1)/np.sum(direction**2),0,1)
            distance=np.linalg.norm(v-a-fraction[...,None]*direction,axis=-1)
            minimum=np.minimum(minimum,distance)
        return smooth_step(.28*unit_mm-minimum,edge_mm)
    raise ValueError(family)


def scene(shape=(96,96,48), spacing=(1.6,1.6,2.4), seed=91108, family='lobulated'):
    """All geometry is generated; no patient, organ template or clinical labels."""
    shape=tuple(map(int,shape));spacing=np.asarray(spacing,float)
    assert len(shape)==3 and min(shape)>=12 and spacing.shape==(3,) and np.all(spacing>0)
    assert family in FAMILIES
    rng=np.random.default_rng(seed);xyz=coordinates(shape,spacing);extent=(np.asarray(shape)-1)*spacing
    edge=float(max(spacing))
    # A finite rounded box is merely the source/observation support, not an organ.
    scaled=xyz/(.43*extent);support_level=(1-np.sum(scaled**4,axis=-1)**.25)*float(min(.43*extent))
    taper=smooth_step(support_level,edge);body=taper>1e-6
    base=np.full(shape,.08,dtype='float64')
    for length,amplitude in [(12.,.025),(4.,.01)]:
        noise=ndi.gaussian_filter(rng.normal(size=shape),sigma=np.maximum(.6,length/spacing),mode='reflect')
        noise=(noise-noise[body].mean())/max(float(noise[body].std()),1e-8)
        base += amplitude*noise
    # Ordinary structures also have irregular boundaries. Shape is not a lesion label.
    for offset,amplitude,f in [([-.19,.08,.02],.07,'lobulated'),([.16,-.12,-.04],-.05,'crescent')]:
        scales=np.maximum(.10*extent,2.5*spacing)
        ordinary=shape_field(xyz,np.asarray(offset)*extent,scales,rotation(rng),f,rng.uniform(-np.pi,np.pi,3),edge)
        base += amplitude*ordinary
    base=(base*taper).astype('float32');base[~body]=0
    center=rng.uniform(-.09,.09,3)*extent
    scales=np.maximum(np.array([.15,.12,.18])*extent,2.5*spacing)
    axes=rotation(rng);phase=rng.uniform(-np.pi,np.pi,3)
    free=normalized(shape_field(xyz,center,scales,axes,family,phase,edge)*taper)
    # Match integrated source volume, peak, center and orientation for a simple-shape control.
    target=float(free.astype('float64').sum());low,high=.18,3.
    for _ in range(28):
        factor=(low+high)/2
        candidate=shape_field(xyz,center,scales*factor,axes,'simple',phase,edge)*taper
        candidate=normalized(candidate)
        if float(candidate.astype('float64').sum())<target: low=factor
        else: high=factor
    simple=candidate
    relative_mass_error=abs(float(simple.astype('float64').sum())-target)/target
    assert relative_mass_error<1e-5,relative_mass_error
    assert np.all(np.isfinite(base)) and np.isfinite(free).all()
    assert not free[~body].any() and not simple[~body].any()
    assert np.count_nonzero(free>=.5)>=3
    b0=np.array([.13,-.09,1.]);b0/=np.linalg.norm(b0)
    return dict(base_chi_ppm=base,unit_freeform=free,unit_simple=simple,body=body,
        spacing_mm=spacing.astype('float32'),b0=b0.astype('float32'),
        metadata=dict(seed=int(seed),family=family,shape=list(shape),center_mm=center.tolist(),scales_mm=scales.tolist(),
            rotation=axes.tolist(),phase=phase.tolist(),edge_mm=edge,relative_integrated_volume_mismatch=relative_mass_error,
            equal_spectrum_or_equal_surface_area_claimed=False,uses_anatomy=False,clinical_lesion_label=False,
            normal_scene_contains_nonzero_susceptibility_and_ordinary_irregular_structures=True))


def intervention(item,amplitude,kind='freeform'):
    assert kind in ['freeform','simple'] and np.isfinite(amplitude)
    delta=np.float32(amplitude)*item['unit_'+kind]
    chi=item['base_chi_ppm']+delta
    if amplitude==0: assert np.array_equal(chi,item['base_chi_ppm'])
    assert not chi[~item['body']].any()
    return chi,delta


def describe(item,kind):
    unit=item['unit_'+kind];spacing=item['spacing_mm']
    gradients=np.gradient(unit,*spacing)
    spectrum=abs(np.fft.rfftn(unit))**2
    return dict(integrated_volume_mm3=float(unit.astype('float64').sum()*np.prod(spacing)),
        core_voxels=int((unit>=.5).sum()),peak=float(unit.max()),
        gradient_energy=float(sum(np.mean(v*v) for v in gradients)),
        total_fourier_energy=float(spectrum.sum()))
