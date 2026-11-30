"""Training-only four-view QSM stream on native geometry. All susceptibility quantities are in ppm."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get('QSM_LAB_BASE', Path.home()/'phantom/condflow_redesign_20261104'))
CLINICAL = BASE/'real_selfsupervised_20261104'
MANIFEST_SHA = 'c0751a1243fde704da70e32d8a843dd9f66ce1c238dd48557f11b6e21d588047'
HELD_SHA = 'f6969152422563f0e37b09b82df42610883f1dbfd573e7f7b35c80f73cfd0c56'
ORGANS = ('liver', 'spleen')
KINDS = ('phantom', 'real_geometry', 'irregular', 'real', 'phantom', 'irregular', 'real_geometry', 'real')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _sha(f)


def _sha(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
    return h.hexdigest()


@lru_cache(1)
def physical_forward():
    # The previous study validated this finite-volume operator on oblique B0. No network is imported or loaded for inference.
    candidates = [Path(os.environ.get('QSM_SREL_ROOT', ROOT.parent/'qsm_spatial_reliability_20261122')),
                  ROOT.parent/'local_reliability_qsm', BASE/'qsm_spatial_reliability_20261122']
    for path in candidates:
        if (path/'data_lr.py').is_file():
            sys.path.insert(0, str(path))
            from data_lr import forward3
            return forward3
    raise FileNotFoundError('Set QSM_SREL_ROOT to the directory containing data_lr.py')


@lru_cache(1)
def clinical_sources():
    import nibabel as nib
    manifest = CLINICAL/'clinical/manifest.json'
    held_file = BASE/'fieldmag_eval_v2_20261117/patient_selection.json'
    assert sha(manifest) == MANIFEST_SHA and sha(held_file) == HELD_SHA
    records = json.loads(manifest.read_text())['records']
    held = {r['patient_key'] for r in json.loads(held_file.read_text())['selected']}
    patient_split = {}
    selected = {}
    for row in sorted(records, key=lambda r:r['candidate_key']):
        patient, split, case = row['patient_key'], row['split'], row['candidate_key']
        if split not in ('train','validation') or patient in held:
            continue
        if patient_split.setdefault(patient,split) != split:
            raise RuntimeError('Source patient appears in more than one split')
        if patient in selected:
            continue
        folder = CLINICAL/'clinical'/row['relative_folder']
        qc = CLINICAL/'clinical_qc'/case
        pack = folder/'input5_holdout3.npz'
        mag = qc/'magnitude_first.nii.gz'
        meta = pack.with_suffix('.json')
        if not all(f.is_file() for f in (pack,mag,meta)):
            continue
        info = json.loads(meta.read_text())['metrics']
        if info['fat_reference_voxels'] < 50 or info['input_echo_indices'] != [0,1,2,4,5]:
            continue
        masks = [qc/'segmentation'/(k+'.nii.gz') for k in ORGANS]
        m = nib.load(mag)
        if any(not f.is_file() for f in masks):
            continue
        organs = [nib.load(f) for f in masks]
        if any(a.shape != m.shape or not np.allclose(a.affine,m.affine,atol=.002) for a in organs):
            continue
        expected = sha(pack)
        historical = pack.with_suffix('.npz.sha256')
        if historical.is_file() and expected != historical.read_text().split()[0]:
            raise ValueError('Clinical source hash mismatch: '+case)
        selected[patient] = dict(patient=patient, case=case, split=split, folder=str(folder), mag=str(mag),
                                 organs=list(map(str,masks)), content=[expected,sha(mag),*[sha(f) for f in masks]])
    splits = {s:tuple(r for r in selected.values() if r['split']==s) for s in ('train','validation')}
    if [len(splits[s]) for s in ('train','validation')] != [20,5] or len(held)!=14:
        raise ValueError('Expected 20 train, 5 development and 14 held-out source patients')
    assets = [{k:v for k,v in r.items() if k in ('patient','case','split','content')} for r in selected.values()]
    provenance = dict(manifest_sha256=MANIFEST_SHA,v2_patient_selection_sha256=HELD_SHA,
                      cohort_content_sha256=hashlib.sha256(json.dumps(assets,sort_keys=True).encode()).hexdigest(),
                      training_patients=len(splits['train']),development_patients=len(splits['validation']),
                      excluded_v2_patients=len(held),one_acquisition_per_patient=True,
                      organ_masks='unreviewed aligned liver/spleen; positive tissue anchors only',
                      train_dev_split='original acquisition source patient split',
                      train_sources=[r['patient'] for r in splits['train']],dev_sources=[r['patient'] for r in splits['validation']])
    return splits, provenance


@lru_cache(maxsize=25)
def read_volume(folder, magpath, organpaths):
    import nibabel as nib
    image = nib.load(magpath)
    with np.load(Path(folder)/'input5_holdout3.npz') as f:
        aff = f['affine']
        if not np.allclose(aff,image.affine,atol=.002) or f['body'].shape != image.shape:
            raise ValueError('Candidate input and magnitude grids differ')
        # Read only input-echo derived field and acquisition metadata. Held-out signal is not loaded.
        raw = dict(field=f['local_field_ppm'].astype('float32'),body=f['body'].astype(bool),
                   valid=f['valid'].astype(bool),ref=f['fat_reference'].astype(bool),mag=np.asarray(image.dataobj,dtype='float32'))
    for label,p in zip(ORGANS,organpaths):
        raw[label] = np.asarray(nib.load(p).dataobj)>0
    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(aff), nib.orientations.axcodes2ornt(('L','A','S')))
    native = {k:np.ascontiguousarray(nib.orientations.apply_orientation(a,transform)) for k,a in raw.items()}
    aff = aff @ nib.orientations.inv_ornt_aff(transform,image.shape)
    spacing = np.linalg.norm(aff[:3,:3],axis=0)
    rot = aff[:3,:3]/spacing
    if not np.allclose(rot.T@rot,np.eye(3),atol=.001):
        raise ValueError('Clinical input grid axes are not orthogonal')
    b0 = rot.T@np.array([0.,0.,1.])
    body = native['body']
    norm = np.percentile(native['mag'][body],99)
    native['mag'] = np.clip(native['mag']/max(norm,1.e-7),0,2).astype('float32')*body
    native['field'] *= body
    native['ref'] &= body
    for label in ORGANS:
        native[label] = ndi.binary_erosion(native[label]&body,iterations=1)
    anchors = [np.argwhere(native[label]) for label in ORGANS]
    anchors.append(np.argwhere(native['ref']))
    return native, spacing.astype('float32'), (b0/np.linalg.norm(b0)).astype('float32'), anchors


def crop_volume(row,n,rng):
    vol,sp,b0,anchors = read_volume(row['folder'],row['mag'],tuple(row['organs']))
    dims=np.array(vol['body'].shape); size=np.minimum(dims,n)
    # Try different organ positions while retaining a fixed-reference subset in the crop.
    for trial in range(32):
        pool=anchors[2 if trial>=14 else int(rng.integers(3))]
        if not len(pool):continue
        center=pool[rng.integers(len(pool))]+rng.integers(-n//6,n//6+1,3)
        if trial>=25:center=pool[rng.integers(len(pool))]
        start=np.clip(center-size//2,0,dims-size)
        sl=tuple(slice(int(a),int(a+s)) for a,s in zip(start,size))
        if vol['ref'][sl].sum()>=6 and vol['body'][sl].mean()>.2:break
    else: raise ValueError('Cannot find a reference-containing native crop for '+row['case'])
    pad=[((n-int(a))//2,(n-int(a)+1)//2) for a in size]
    return {k:np.pad(x[sl],pad) for k,x in vol.items()},sp,b0


@lru_cache(4)
def grid(n):
    return tuple(x.astype('float32') for x in np.ogrid[:n,:n,:n])


def coord(n):
    return tuple((x-(n-1)/2)/(n/2) for x in grid(n))


def ellipsoid(grid_,center,radii):
    return sum(((x-c)/r)**2 for x,c,r in zip(grid_,center,radii))


def make_phantom(n,rng,irregular):
    g=coord(n);x,y,z=g
    off=rng.uniform(-.10,.10,3);axes=rng.uniform([.72,.65,.74],[1.24,1.18,1.55])
    rho=ellipsoid(g,off,axes)
    if irregular:
        rho+=.14*np.sin(x*4+y*5)*np.cos(z*5)
    body=rho<1
    mask=rho<(1+rng.uniform(0,.12))**2
    # Known signal-poor cavities inside the measurement mask; their phases are unreliable.
    void=ellipsoid(g,rng.uniform(-.32,.32,3),rng.uniform(.08,.23,3))<1
    tissue=body & ~void
    ref=tissue&(rho>.66)
    region0=rng.uniform(-.10,.15)
    chi=np.full((n,n,n),region0,dtype='float32')
    mag=np.full_like(chi,rng.uniform(.20,.68))
    for i in range(int(rng.integers(7,14))):
        center=rng.uniform(-.65,.65,3);radii=rng.uniform(.12,.62,3)
        r=ellipsoid(g,center,radii)
        if irregular:
            r+=rng.uniform(.15,.5)*np.sin(8*x+i+3*z)*np.cos(7*y+i)
        obj=np.clip((1-r)*rng.uniform(3.,12.),0.,1.).astype('float32')
        gain=rng.uniform(-.35,.62) if i else rng.uniform(.25,1.45)
        chi+=gain*obj
        # Some susceptibility boundaries have no corresponding magnitude edge.
        if rng.random()<.72:mag+=rng.uniform(-.25,.60)*obj
    chi=ndi.gaussian_filter(chi,rng.uniform(.25,.7))*tissue
    chi=(chi-chi[ref].mean())*tissue
    mag=np.maximum(mag,.07)*tissue
    mag=mag/max(float(np.percentile(mag[tissue],98)),.1)
    if rng.random()<.05:chi.fill(0.)
    sp=rng.uniform([1.05,1.05,1.4],[2.1,2.1,3.9]).astype('float32')
    # Most acquired B0 vectors are near slice normal; include oblique cases.
    b0=np.array([*rng.uniform(-.36,.36,2),1.],dtype='float32');b0/=np.linalg.norm(b0)
    return dict(body=tissue,mask=mask,ref=ref,mag=mag.astype('float32'),chi=chi,tissue_valid=mask),sp,b0


def geometric_truth(d,rng):
    m=d['body'];v=ndi.gaussian_filter(d['mag'],rng.uniform(.65,1.6))
    if rng.random()<.35:
        g=coord(m.shape[0]);v=sum(w*np.sin(x*rng.uniform(2.,9.)+rng.uniform(-3.,3.)) for w,x in zip(rng.uniform(.3,1.,3),g))
    edges=np.quantile(v[m],[.15,.36,.63,.86])
    levels=rng.uniform(-.24,.35,5)
    chi=levels[np.digitize(v,edges)].astype('float32')
    for organ in ORGANS:
        chi+=np.float32(rng.uniform(-.18,.9))*d[organ]
    chi=ndi.gaussian_filter(chi,rng.uniform(.45,.85))*m
    return (chi-chi[d['ref']].mean())*m


def intervention(d,sp,rng):
    safe=d['body']&~d['ref']
    if 'valid' in d:safe &= d['valid']
    interior=ndi.binary_erosion(safe,iterations=2)
    organ=d.get(rng.choice(ORGANS))
    if organ is not None and rng.random()<.6 and (organ&interior).sum()>30:interior=interior&organ
    pool=np.argwhere(interior)
    if not len(pool):pool=np.argwhere(safe)
    if not len(pool):raise ValueError('Empty tissue for susceptibility intervention')
    center=pool[rng.integers(len(pool))]
    radius=rng.choice([4.,6.,9.,14.])*rng.uniform(.8,1.2)
    x,y,z=[(g-c)*s/radius for g,c,s in zip(grid(d['body'].shape[0]),center,sp)]
    variant=rng.integers(3)
    r=x*x+(y/.85)**2+(z/1.2)**2
    if variant==1:r=np.minimum(r,((x-.7)/.74)**2+(y/.7)**2+z*z)
    if variant==2:r=((x-.45*np.sin(1.8*z))/.6)**2+(y/.55)**2+(z/1.65)**2
    obj=np.clip((1-r)*3.5,0,1)*safe
    amplitude=float(rng.choice([-.15,-.08,-.03,-.015,.015,.03,.08,.15]))
    return (obj*amplitude).astype('float32'),obj>.5,amplitude


def artifact_views(d,rng,index):
    mask,body=d['mask'],d['body'];n=mask.shape[0];g=grid(n)
    pool=np.argwhere(body)
    center=pool[rng.integers(len(pool))]
    bump=np.exp(-.5*ellipsoid(g,center,rng.uniform(.09,.24,3)*n)).astype('float32')
    # Both perturbation masks are independent of chi, including when a small positive/negative pathology is present.
    low=body&(bump>.55)
    mag=d['mag'].copy()
    if rng.random()<.65:
        mag*=1.-np.float32(rng.uniform(.70,.98))*bump
    else:low=np.zeros_like(body)
    edge_center=pool[rng.integers(len(pool))]
    edge=(ellipsoid(g,edge_center,rng.uniform(.05,.16,3)*n)<1)&body
    if rng.random()<.55:mag=np.clip(mag+rng.choice([-.22,.35])*edge,0,2)
    else:edge.fill(False)
    profile=str(rng.choice(['stationary','regional','magnitude','exterior','mixed']))
    envelope=np.ones(mask.shape,'float32')
    if profile in ('regional','mixed'):
        c=pool[rng.integers(len(pool))]
        envelope+=rng.uniform(2.,6.)*np.exp(-.5*ellipsoid(g,c,rng.uniform(.06,.19,3)*n))
    if profile in ('magnitude','mixed'):envelope*=np.clip(1/np.sqrt(mag+.055),.5,4)
    if profile=='exterior':envelope+=3*(mask&~body)
    envelope*=mask;envelope/=max(np.sqrt(np.mean(envelope[mask]**2)),1e-8)
    rms=float(rng.choice([0.,.002,.006,.01,.018,.032],p=[.18,.10,.17,.27,.18,.10]))
    scale=envelope*rms
    corr=bool(rng.integers(2))
    def draw():
        z=rng.standard_normal(mask.shape,dtype='float32')
        if corr:z=.25*z+.75*ndi.gaussian_filter(z,1.)
        return (z/np.sqrt(np.mean(z[mask]**2))*scale).astype('float32')
    # Harmonic background approximates distant sources; shared member of both acquisitions and both interventions.
    xyz=coord(n);x,y,z=xyz
    bg=(rng.normal()*x+rng.normal()*y+rng.normal()*z+rng.normal()*x*y+rng.normal()*y*z)*mask
    bg_rms=float(rng.choice([0.,.002,.008,.018,.035],p=[.52,.1,.16,.16,.06]))
    bg=(bg*bg_rms/max(np.sqrt(np.mean(bg[mask]**2)),1e-8)).astype('float32')
    return mag,draw(),draw(),scale,bg,rms,profile,low,edge


def amend_magnitude(mag, d, seed, step):
    """Complex single-coil magnitude floor and partial volume on training phantoms only.

    The error scale for field observations has already been sampled. A separate random
    stream alters only the observable magnitude. Susceptibility and the support mask
    remain fixed, including for signal-poor but genuine tissue.
    """
    rng=np.random.default_rng(np.random.SeedSequence([43825097,int(seed),int(step)]))
    mask=d['mask'];tissue=d['body'];cavity=mask&~tissue
    n=mag.shape[0];g=grid(n)
    # Introduce a dark, spatially continuous tissue patch with real susceptibility unchanged.
    interior=ndi.binary_erosion(tissue,iterations=2)
    sites=np.argwhere(interior if interior.any() else tissue)
    center=sites[rng.integers(len(sites))]
    r=ellipsoid(g,center,rng.uniform(.10,.20,3)*n)
    fade=np.clip((1.5-r)/.65,0,1)
    fade=fade*fade*(3.-2.*fade)
    floor_fraction=rng.uniform(.015,.24)
    envelope=mag*(1.-(1.-floor_fraction)*fade)

    # Mild spill-in follows the adjacent tissue intensities and falls off naturally at boundaries.
    mixed=ndi.gaussian_filter(envelope,rng.uniform(.7,1.5),mode='nearest')
    envelope=np.where(cavity, rng.uniform(.45,.95)*mixed, envelope)
    if cavity.any() and rng.random()<.65:
        enclosed=ndi.binary_fill_holes(tissue) & cavity
        candidates=np.argwhere(enclosed if enclosed.any() else cavity)
        center=candidates[rng.integers(len(candidates))]
        bump=np.exp(-.5*ellipsoid(g,center,rng.uniform(.055,.14,3)*n))
        # Occasional signal in source-free material couples only to the magnitude channel.
        envelope+=cavity*bump*rng.uniform(.12,.45)

    # Quadrature noise yields a Rayleigh floor for a signal-free voxel and Rician
    # magnitude for tissue. Units refer to the p99-normalized magnitude channel.
    sigma=float(np.exp(rng.uniform(np.log(.014),np.log(.075))))
    real=envelope+sigma*rng.standard_normal(mask.shape,dtype=np.float32)
    imag=sigma*rng.standard_normal(mask.shape,dtype=np.float32)
    return (np.clip(np.hypot(real,imag),0,2)*mask).astype(np.float32)


class ScratchData:
    def __init__(self,split='train',device='cuda',patch=64):
        if split not in ('train','validation') or patch<32:raise ValueError((split,patch))
        self.split=split;self.device=device;self.patch=int(patch)
        splits,self.provenance=clinical_sources()
        self.rows=splits[split]

    def get(self,seed,step):
        rng=np.random.default_rng(np.random.SeedSequence([83412077,int(seed),int(step),int(self.split=='validation')]))
        kind=KINDS[int(step)%len(KINDS)];n=self.patch
        if kind in ('phantom','irregular'):
            d,sp,b=make_phantom(n,rng,kind=='irregular')
            source='procedural:'+str(self.split)+':'+str(seed)+':'+str(step)
        else:
            row=self.rows[int(rng.integers(len(self.rows)))];source=row['patient']
            d,sp,b=crop_volume(row,n,rng)
            d['mask']=d['body']
            # Unannotated real tissues have no occupancy supervision; only eroded annotated cores contribute.
            d['tissue_valid']=(d['liver']|d['spleen'])&d['body']&d['valid']
            d['chi']=geometric_truth(d,rng) if kind=='real_geometry' else None
        delta,core,amp=intervention(d,sp,rng)
        mag,a,bnoise,scale,bg,rms,profile,low,edge=artifact_views(d,rng,step)
        if self.split=='train' and kind in ('phantom','irregular'):
            mag=amend_magnitude(mag,d,seed,step)
        def t(x):
            return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device=self.device)[None,None]
        mask=t(d['mask']);dm=t(delta);background=t(bg)
        if d['chi'] is None:
            orig=t(d['field'])*mask;df=physical_forward()(dm,sp,b)*mask;truth=None;clean=None
        else:
            chi=t(d['chi']);clean,df=(physical_forward()(torch.cat((chi,dm)),sp,b)*mask).split(1)
            orig=clean;truth=torch.cat((chi,chi+dm,chi,chi+dm))
        fa=orig+background+t(a);fb=orig+background+t(bnoise)
        return dict(fields=torch.cat((fa,fa+df,fb,fb+df)),mag=t(mag).expand(4,-1,-1,-1,-1),mask=mask,
                    reference=t(d['ref']),core=t(core),delta=dm,truth=truth,scale=t(scale),tissue=t(d['body']),
                    tissue_valid=t(d['tissue_valid']),rms=rms,spacing=sp,b0=b,kind=kind,source=source,amplitude=amp,
                    profile=profile,clean_field=clean,high_noise=t((scale>rms*1.5)&d['mask']),
                    low_mag_tissue=t(low),tissue_exterior=t(d['mask']&~d['body']),magnitude_only_edge=t(edge))
