"""Extract normalized six-echo discrepancy from independent measured donors and quilt its texture.

No target echoes or reconstructed target fields enter the transfer. Training-pair
provenance, phase conventions, coverage and measured discrepancy scales are recorded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage as nd

from common_fit_measured import echo_basis
from signal_forward import atomic_json

PAIRS = {4: 1, 6: 3, 9: 8, 13: 7}
PATCH = (72, 72, 8)
OVERLAP = (16, 16, 2)


def donor_vectors(y, basis):
    """Refit original six-peak water/fat model, remove field/initial phase, divide by observed RMS."""
    te, _, span, grid, q, model = basis
    scores = (y @ model).reshape(-1, len(q), 2, len(grid)).abs().square().sum(2)
    best = scores.flatten(1).argmax(1)
    h, j = best // len(grid), best % len(grid)
    ar = torch.arange(len(y), device=y.device)
    left = scores[ar, h, (j-1).clamp_min(0)]
    mid = scores[ar, h, j]
    right = scores[ar, h, (j+1).clamp_max(len(grid)-1)]
    delta = ((right-left)/(2*(2*mid-right-left).clamp_min(1e-12))).clamp(-.5,.5)
    delta[(j==0) | (j==len(grid)-1)] = 0
    freq = grid[j] + delta*(span/len(grid))
    aligned = y * torch.exp(-2j*np.pi*freq[:,None]*te)
    frame = q[h]
    modelled = torch.bmm(torch.bmm(aligned[:,None],frame.conj()), frame.transpose(1,2)).squeeze(1)
    residual = aligned - modelled
    # Use the strongest modelled demodulated echo as phase anchor. This also
    # works for fat-rich voxels with opposed-phase first echo cancellation.
    anchor = modelled[ar,modelled.abs().argmax(1)]
    phase = anchor.conj() / anchor.abs().clamp_min(1.e-8)
    rms = y.abs().square().mean(1).sqrt()
    vectors = residual * phase[:,None] / rms.clamp_min(1.e-8)[:,None]
    return vectors.cpu().numpy(), rms.cpu().numpy()


def valid_centers(reliable, gradient, energy, patch_shape, rng):
    """Sample legal overlapping source cuboids, minimizing empty source and strong magnitude interfaces."""
    full = nd.uniform_filter(reliable.astype('f4'), size=patch_shape, mode='constant')
    edge_share = nd.uniform_filter(gradient.astype('f4'), size=patch_shape, mode='constant')
    sampled = tuple(slice(x//2, n-(x-x//2)+1, step) for x,n,step in zip(patch_shape, reliable.shape, (6,6,2)))
    for coverage, high_edges in ((.985,.18),(.955,.23),(.92,.28)):
        coords = np.argwhere((full[sampled]>=coverage)&(edge_share[sampled]<=high_edges))
        if len(coords)>=40:
            break
    if len(coords)<10:
        raise ValueError(f"Inadequate source support: {len(coords)} eligible patch centers")
    offsets = np.array([s.start for s in sampled])
    step = np.array([s.step for s in sampled])
    centers = coords*step+offsets
    # Sampling across location induces the empirical distribution, including
    # both quiet and high-mismatch neighborhoods; no target data involved.
    count = min(180,len(centers))
    ids = rng.choice(len(centers),count,replace=False)
    selected = centers[ids]
    return selected, dict(candidate_centers=int(len(centers)), unique_patches=int(count),
                          minimum_reliable_coverage=coverage, maximum_high_gradient_fraction=high_edges)


def extract_patches(ds, out, donor, target, rng):
    source, dest = (ds/'data'/f'sample_{x:06d}' for x in (donor,target))
    rec, trg = (json.loads((p/'record.json').read_bytes()) for p in (source,dest))
    if rec['source_key']==trg['source_key']:
        raise ValueError("Donor and target share source_key")
    base = ds/'sources'/rec['source_key']
    src_ref = nib.load(base/'signal_support.nii.gz')
    target_ref = nib.load(dest/'roi_mask.nii')
    ref = nib.load(source/'roi_mask.nii')
    if src_ref.shape!=ref.shape or not np.allclose(src_ref.affine,ref.affine,atol=2.e-4,rtol=0):
        raise ValueError("Donor signal/mask grid mismatch")
    target_ras = nib.orientations.io_orientation(target_ref.affine)
    transform = nib.orientations.ornt_transform(nib.orientations.io_orientation(ref.affine),target_ras)
    to_target = lambda a: nib.orientations.apply_orientation(a, transform)
    spacing_d = nib.affines.voxel_sizes(ref.affine)[np.argsort(transform[:,0])]
    spacing_t = nib.affines.voxel_sizes(target_ref.affine)
    if not np.allclose(spacing_d, spacing_t, atol=.025):
        raise ValueError("Transfer requires physically matched sample spacing")
    meta = json.loads((base/'field_init_ready.json').read_bytes())
    tes, target_tes = np.array(rec['echo_times_ms']),np.array(trg['echo_times_ms'])
    if len(tes)!=6 or max(abs(tes-target_tes))>.08 or not np.allclose(tes, np.asarray(meta['echo_times_s'])*1e3):
        raise ValueError(f"Echo schedule mismatch: {tes} vs {target_tes}")
    if abs(rec['center_frequency_hz']/trg['center_frequency_hz']-1)>.005:
        raise ValueError("Center frequency differs by over 0.5%")
    support = np.asarray(src_ref.dataobj)>0
    indices = np.flatnonzero(support)
    signal = np.load(base/'measured.npy',mmap_mode='r')
    if signal.shape!=(len(indices),len(tes)) or signal.dtype.kind!='c':
        raise ValueError('Unsupported echo array')
    basis=echo_basis(tes,rec['center_frequency_hz'])
    v=np.zeros((*support.shape,len(tes)), dtype=np.complex64)
    mag=np.zeros(support.shape,dtype=np.float32)
    vf = v.reshape(-1,len(tes))
    for start in range(0,len(indices),16384):
        selected = slice(start,start+16384)
        y = torch.from_numpy(np.array(signal[selected],dtype=np.complex64)).to('cuda')
        vec,m = donor_vectors(y,basis)
        vf[indices[selected]]=vec
        mag.flat[indices[selected]]=m
    roi = support & (np.asarray(ref.dataobj)>0)
    floor = float(np.percentile(mag[roi], 3))
    reliable = nd.binary_erosion(roi, structure=np.ones((3,3,3),bool)) & (mag>floor)
    # Reject patch centers dominated by magnitude interfaces or by air/zero
    # signal. The magnitude and support are not included in the transfer maps.
    smooth_log = nd.gaussian_filter(np.log(np.maximum(mag, floor+1.e-8)),(1.4,1.4,.5))
    gradient = np.hypot(*np.gradient(smooth_log,axis=(0,1)))
    gradient = gradient>=np.percentile(gradient[reliable],90)
    v, reliable, gradient = map(to_target,(v,reliable,gradient))
    energy = np.sqrt(np.mean(abs(v)**2,axis=3))
    centers, desc = valid_centers(reliable, gradient, energy, PATCH,rng)
    patches=[]
    for center in centers:
        begin = center-np.array(PATCH)//2
        box = tuple(slice(i,i+n) for i,n in zip(begin,PATCH))
        good = reliable[box]
        block=v[box].copy()
        if not good.all():
            # Inpaint only tiny source holes without transplanting donor outlines.
            near = nd.distance_transform_edt(~good,return_distances=False, return_indices=True)
            block[~good] = block[tuple(ax[~good] for ax in near)]
        patches.append(block)
    desc.update(donor_key=rec['source_key'], target_key=trg['source_key'],
                donor_residual_quantiles_p10p50p90=np.percentile(energy[reliable],[10,50,90]).tolist(),
                donor_echo_times_ms=tes.tolist(), echo_times_ms=target_tes.tolist(),
                donor_center_frequency_hz=rec['center_frequency_hz'], target_center_frequency_hz=trg['center_frequency_hz'],
                min_magnitude_rms=floor,donor_orient_to_target=transform.tolist(),target_spacing_mm=spacing_t.tolist())
    return patches, target_ref, desc


def starts(n, window, overlap):
    s=list(range(0,n-window+1,window-overlap))
    if s[-1]!=n-window:
        s.append(n-window)
    return s


def quilt(patches, ref, dest, rng):
    shape=ref.shape
    w = np.ones(PATCH,dtype=np.float32)
    for axis,(n,ov) in enumerate(zip(PATCH,OVERLAP)):
        tap=np.ones(n,dtype=np.float32)
        ramp=np.sin(.5*np.pi*(np.arange(ov)+.5)/ov)**2
        tap[:ov]=ramp;tap[-ov:]=ramp[::-1]
        dims=[1,1,1];dims[axis]=n
        w*=tap.reshape(dims)
    output=np.lib.format.open_memmap(dest,mode='w+',shape=(*shape,6),dtype='complex64')
    output[...] = 0
    energy=np.zeros(shape,dtype='float32')
    coverage=np.zeros(shape,dtype='float32')
    total=0
    for z in starts(shape[2],PATCH[2],OVERLAP[2]):
        for x in starts(shape[0],PATCH[0],OVERLAP[0]):
            for y in starts(shape[1],PATCH[1],OVERLAP[1]):
                p=patches[rng.integers(len(patches))]
                p=p[::rng.choice([-1,1]),::rng.choice([-1,1]),::rng.choice([-1,1]),:]
                # Random complex phase prevents broad field/receiver phase transfer.
                # Same phase for each of the six echoes preserves within-voxel covariance.
                phase=np.exp(1j*rng.uniform(0,2*np.pi)).astype('complex64')
                box=(slice(x,x+PATCH[0]),slice(y,y+PATCH[1]),slice(z,z+PATCH[2]))
                output[box]+=p*(phase*w[...,None])
                energy[box]+=w*np.mean(abs(p)**2,axis=3)
                coverage[box]+=w
                total+=1
    if not np.all(coverage>0):
        raise ValueError('Uncovered target voxels')
    roi=np.asarray(ref.dataobj)>0
    amp=np.zeros(shape,dtype=np.float32)
    for z in range(shape[-1]):
        slab=output[:,:,z,:]
        target_amp=np.sqrt(energy[:,:,z]/coverage[:,:,z])
        actual=np.sqrt(np.mean(abs(slab)**2,axis=-1))
        scale=target_amp/np.maximum(actual,1.e-9)
        slab*=scale[...,None]
        slab[~roi[:,:,z]]=0
        amp[:,:,z]=target_amp*roi[:,:,z]
    output.flush()
    if not np.isfinite(amp).all() or not np.all(amp[roi]>0):
        raise ValueError('Invalid synthesized relative residual amplitude')
    return total, amp


@torch.inference_mode()
def main(ds, exp, donor, target):
    if PAIRS.get(target)!=donor:
        raise ValueError("Use prespecified distinct TE-matched donor assignments")
    if ds.resolve()==exp.resolve() or ds.resolve() in exp.resolve().parents:
        raise ValueError('Use an isolated experiment output')
    dest=exp/f'sample_{target:06d}'/'empirical'
    dest.mkdir(parents=True,exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    seed=6216700+target
    rng=np.random.default_rng(seed)
    patches, ref, desc = extract_patches(ds,exp,donor,target,rng)
    tmp=dest/'echo_residual.partial.npy'
    n,amp=quilt(patches,ref,tmp,rng)
    tmp.replace(dest/'echo_residual.npy')
    header=ref.header.copy();header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(amp,ref.affine,header),dest/'relative_rms.nii')
    desc.update(seed=seed,target_id=target,donor_id=donor,affine=ref.affine.tolist(),shape=list(ref.shape),
                patch_native_voxels=list(PATCH),overlap_native_voxels=list(OVERLAP),quilt_tiles=n,
                synthesized_rms_p10p50p90=np.percentile(amp[amp>0],[10,50,90]).tolist(),
                noise_convention='dimensionless demodulated six-echo discrepancy divided by observed donor train RMS; random patch phase, blended with local RMS preserved',
                version_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    atomic_json(dest/'record.json',desc)
    print('empirical done',target,'donor',donor,'p10/p50/p90',desc['synthesized_rms_p10p50p90'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--donor',type=int,required=True)
    p.add_argument('--target',type=int,required=True)
    a=p.parse_args()
    main(a.dataset,a.out,a.donor,a.target)
