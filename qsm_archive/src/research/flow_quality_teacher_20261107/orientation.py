"""Coordinate reorientation of every paired input/target, including B0 and spacing.

This provides no new independent anatomy or susceptibility realization.
"""
import hashlib
import torch

def orientation_index(seed,update):
    return hashlib.sha256(f'quality-teacher-orientation:{seed}:{update}'.encode()).digest()[0]%16

def specification(index):
    assert isinstance(index,int) and 0<=index<16
    permutation=(1,0,2) if index&1 else (0,1,2)
    signs=tuple(-1 if index&(2<<axis) else 1 for axis in range(3))
    return permutation,signs

def reorient_tensor(value,index):
    assert value.ndim==5
    permutation,signs=specification(index)
    result=value.permute(0,1,*(axis+2 for axis in permutation))
    flips=[axis+2 for axis,sign in enumerate(signs) if sign<0]
    return (result.flip(flips) if flips else result).contiguous()

def reorient_geometry(geometry,index):
    assert geometry.ndim==2 and geometry.shape[1]==6
    permutation,signs=specification(index)
    return torch.cat([geometry[:,:3][:,permutation],geometry[:,3:][:,permutation]*geometry.new_tensor(signs)],1)

def reorient_metadata(row,index):
    permutation,signs=specification(index)
    return dict(row,shape=[row['shape'][i] for i in permutation],spacing_mm=[row['spacing_mm'][i] for i in permutation],
        b0=[row['b0'][i]*sign for i,sign in zip(permutation,signs)],coordinate_augmentation_index=index)
