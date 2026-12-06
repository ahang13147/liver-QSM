"""Forward model only. Susceptibility labels are hard-linked read-only from truth_sources."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy.fft import next_fast_len
import torch

ROOT=Path(os.environ.get('QSM_DATASET', '.')).resolve()
FAT_PPM=[-3.8,-3.4,-2.6,-1.94,-.39,.6]
FAT_WEIGHTS=[.087,.693,.128,.004,.039,.048]

def atomic_json(path,obj):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def save_map(path,values,ref):
    array=values.cpu().numpy().astype('float32',copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f'Nonfinite output {path}')
    image=nib.Nifti1Image(array,ref.affine)
    image.header.set_xyzt_units('mm')
    for name in ('qform','sform'):
        matrix,code=getattr(ref,'get_'+name)(coded=True)
        getattr(image,'set_'+name)(matrix,int(code))
    nib.save(image,path)

def make_kernel(shape,spacing,b0):
    # Pad laterally by at least 30 mm, superior/inferior by 48 mm along slab axis.
    padded=[next_fast_len(n+2*int(np.ceil(mm/s))) for n,s,mm in zip(shape,spacing,(30,30,48))]
    pads=[((size-n)//2,(size-n+1)//2) for size,n in zip(padded,shape)]
    a,b,c=[fn(n,d=float(s),device='cuda') for fn,n,s in zip(
        (torch.fft.fftfreq,torch.fft.fftfreq,torch.fft.rfftfreq),padded,spacing)]
    x,y,z=a[:,None,None],b[None,:,None],c[None,None,:]
    k=1/3-(x*b0[0]+y*b0[1]+z*b0[2]).square()/(x*x+y*y+z*z).clamp_min(1e-15)
    k[0,0,0]=0.
    return k,pads

def dipole(source,k,pads,extend):
    # Nonperiodic FOV. Background branch continues slab anatomy past first and last slices.
    f=torch.nn.functional.pad
    y=f(source[None,None],(*pads[2],0,0,0,0),mode='replicate')[0,0] if extend else f(source,(*pads[2],))
    y=f(y,(0,0,*pads[1],*pads[0]))
    result=torch.fft.irfftn(torch.fft.rfftn(y)*k,s=y.shape)
    return result[tuple(slice(s,s+n) for (s,_),n in zip(pads,source.shape))].contiguous()

def acquisition(field,mask,fat,r2,meta,params):
    te=torch.tensor(meta['echo_times_ms'],device='cuda',dtype=torch.float32)*.001
    assert len(te)>=3 and torch.all(te[1:]>te[:-1])
    hz_per_ppm=meta['center_frequency_hz']*1.e-6
    assert 10<hz_per_ppm<500
    phases=torch.tensor(FAT_PPM,device='cuda')
    weights=torch.tensor(FAT_WEIGHTS,device='cuda');weights/=weights.sum()
    fat_basis=(torch.exp(2j*np.pi*hz_per_ppm*te[:,None]*phases)*weights).sum(1)
    base=torch.stack([torch.ones_like(fat_basis),fat_basis],dim=1)
    span=float(1/torch.diff(te).median())
    grid=torch.arange(64,device='cuda')*(span/64)-span/2
    # Three relaxation hypotheses avoid forcing short-T2* signal into an off-resonance estimate.
    relax=torch.tensor([25.,90.,220.],device='cuda')
    bases=torch.linalg.qr(base[None]*torch.exp(-relax[:,None,None]*te[None,:,None]))[0]
    demod=torch.exp(-2j*np.pi*te[:,None]*grid)
    model=(bases.permute(1,0,2).conj()[:,:,:,None]*demod[:,None,None,:]).reshape(len(te),-1).contiguous()
    phi,relative,mag=[torch.zeros_like(field) for _ in range(3)]
    gen=torch.Generator(device='cuda').manual_seed(params['noise_seed'])
    nx,ny,nz=field.shape
    # Model normalized proton density plus smooth receive sensitivity (no texture passed to chi).
    gx=torch.linspace(-1,1,nx,device='cuda')[:,None]
    gy=torch.linspace(-1,1,ny,device='cuda')[None,:]
    gain=1+params['gain_xy'][0]*gx+params['gain_xy'][1]*gy
    for z in range(nz):
        valid=mask[:,:,z]
        f=fat[:,:,z,None]
        signal=gain[:,:,None]*torch.exp(-r2[:,:,z,None]*te)*((1-f)+f*fat_basis)*torch.exp(
            1j*(params['phase0_rad']+2*np.pi*field[:,:,z,None]*hz_per_ppm*te))*valid[:,:,None]
        scale=(params['snr']*np.sqrt(2))**-1
        eps=torch.randn(signal.shape,device='cuda',dtype=torch.complex64,generator=gen)
        signal=signal+eps*(scale*np.sqrt(2)) # torch complex standard normal: each quadrature variance 1/2
        mag[:,:,z]=signal[:,:,0].abs()
        obs=signal[valid].contiguous()
        if not len(obs):continue
        freqs=[];errs=[]
        for y in obs.split(32768):
            scores=(y@model).reshape(-1,len(relax),2,len(grid)).abs().square().sum(2)
            best=scores.flatten(1).argmax(1);h=best//len(grid);j=best%len(grid)
            ar=torch.arange(len(y),device='cuda')
            left=scores[ar,h,(j-1).clamp_min(0)];mid=scores[ar,h,j];right=scores[ar,h,(j+1).clamp_max(len(grid)-1)]
            delta=((right-left)/(2*(2*mid-right-left).clamp_min(1e-12))).clamp(-.5,.5)
            delta[(j==0)|(j==len(grid)-1)]=0
            freq=grid[j]+delta*(span/len(grid))
            aligned=y*torch.exp(-2j*np.pi*freq[:,None]*te)
            q=bases[h]
            coef=torch.bmm(aligned[:,None],q.conj())
            res=aligned-torch.bmm(coef,q.transpose(1,2)).squeeze(1)
            freqs.append(freq/hz_per_ppm)
            errs.append(torch.linalg.vector_norm(res,dim=1)/torch.linalg.vector_norm(y,dim=1).clamp_min(1e-9))
        phi[:,:,z][valid]=torch.cat(freqs);relative[:,:,z][valid]=torch.cat(errs)
    return phi,relative,mag,span

@torch.inference_mode()
def run(row):
    tag=f"sample_{row['id']:06d}"
    src=ROOT/'truth_sources'/tag;dest=ROOT/'data'/tag
    if (dest/'record.json').is_file():return
    work=ROOT/'signal_work'/tag;work.mkdir(parents=True,exist_ok=True)
    meta=json.loads((src/'meta.json').read_bytes())
    ref=nib.load(src/'chi_gt.nii')
    def read(name):
        im=nib.load(src/(name+'.nii'))
        assert im.shape==ref.shape and np.allclose(ref.affine,im.affine,atol=1e-4),name
        x=np.asarray(im.dataobj,dtype=np.float32)
        assert np.isfinite(x).all(),name
        return torch.tensor(x,device='cuda')
    chi=read('chi_gt');mask=read('roi_mask')>.5;body=read('body_mask')>.5
    fat=read('fat_fraction');r2=read('r2star');gas=read('gas_mask');lung=read('lung_mask')
    assert mask.any() and float(fat.min())>=-1e-5 and float(fat.max())<=1.00001 and r2.min()>=0
    spacing=nib.affines.voxel_sizes(ref.affine)
    b0=np.asarray(meta.get('b0_voxel',(ref.affine[:3,:3]/spacing).T@np.array([0.,0.,1.])),dtype='float64')
    assert abs(np.linalg.norm(b0)-1)<.001
    rng=np.random.default_rng(5110000+row['seed']);params=dict(
        noise_seed=int(rng.integers(1,2**31)),snr=float(np.exp(rng.uniform(np.log(35),np.log(155)))),
        phase0_rad=float(rng.uniform(-np.pi,np.pi)),gain_xy=rng.uniform(-.12,.12,2).tolist(),
        air_ppm=float(rng.uniform(8.8,9.6)),lung_fill=float(rng.uniform(.5,.8)),gas_fill=float(rng.uniform(.65,1)),
        shim_coeff=rng.uniform(-.3,.3,4).tolist())
    k,pads=make_kernel(chi.shape,spacing,b0);local=dipole(chi,k,pads,False)
    body_source=-params['air_ppm']*body+params['air_ppm']*torch.maximum(lung*params['lung_fill'],gas*params['gas_fill'])*body
    total=dipole(chi+body_source,k,pads,True)
    x,y,z=[torch.linspace(-1,1,n,device='cuda') for n in chi.shape];s=params['shim_coeff']
    total+=s[0]*x[:,None,None]+s[1]*y[None,:,None]+s[2]*z[None,None,:]+s[3]*x[:,None,None]*y[None,:,None]
    reference=float(total[::3,::3,::2][mask[::3,::3,::2]].median())
    assert np.isfinite(reference)
    total-=reference
    fitted,res,mag,span=acquisition(total,mask,fat,r2,meta,params)
    bg=total-local
    assert float(torch.max(torch.abs((local+bg-total)[mask])))<1e-4
    for name,value in [('phi_local',local*mask),('phi_total',total*mask),('phi_background',bg*mask),
                       ('phi_fitted',fitted),('fit_residual',res),('mag_first',mag)]:
        save_map(work/(name+'.nii'),value,ref)
    for name in ('chi_gt','roi_mask','body_mask','fat_fraction','r2star','gas_mask','lung_mask'):
        path=work/(name+'.nii')
        if not path.exists():os.link(src/path.name,path)
        assert os.path.samefile(path,src/path.name)
    mean_abs_error=float((fitted-total)[mask].abs().mean())
    rec=dict(**row,geometry_shape=list(ref.shape),b0_voxel=b0.tolist(),echo_times_ms=meta['echo_times_ms'],
        center_frequency_hz=meta['center_frequency_hz'],observation_parameters=params,unit_phi='ppm',
        center_frequency_adjustment_ppm=reference,mean_abs_fit_error_ppm=mean_abs_error,fit_search_half_width_hz=span/2,
        mask_voxels=int(mask.sum()),source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        truth_unchanged_hardlink=True,source_metadata_path=str((src/'meta.json').relative_to(ROOT)))
    atomic_json(work/'record.json',rec);dest.parent.mkdir(exist_ok=True);work.rename(dest)
