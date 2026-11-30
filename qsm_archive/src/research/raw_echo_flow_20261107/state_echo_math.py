"""Analytic prototype only; NOT part of the sealed current training experiment.

Remove a proposed susceptibility state's predicted field from a raw echo Gram
matrix. This keeps the observation in its complex periodic representation;
it does not select a water/fat/field branch or project chi toward a fitted field.
"""
import torch


def dephase_gram(features,field_ppm,phase_per_ppm):
    """G_ij -> G_ij exp(-i*(kappa_i-kappa_j)*field), preserving RSS.

    features: B,E^2+1,X,Y,Z; field: B,1,X,Y,Z; kappa: B,E.
    Inputs are already normalized/packed by echo_gram. No chi/body labels enter.
    The caller determines the physical field, e.g. D(body*z_t).
    """
    assert features.ndim==5 and field_ppm.shape==(len(features),1,*features.shape[2:])
    assert phase_per_ppm.ndim==2 and len(phase_per_ppm)==len(features)
    echo_count=phase_per_ppm.shape[1]
    assert features.shape[1]==echo_count**2+1
    result=list(features[:,:echo_count].float().unbind(1))
    channel=echo_count
    for i in range(echo_count):
        for j in range(i+1,echo_count):
            angle=(phase_per_ppm[:,i]-phase_per_ppm[:,j])[:,None,None,None]*field_ppm[:,0].float()
            real=features[:,channel].float();imag=features[:,channel+1].float();channel+=2
            cosine=torch.cos(angle);sine=torch.sin(angle)
            result.extend([real*cosine+imag*sine,imag*cosine-real*sine])
    result.append(features[:,-1].float())
    return torch.stack(result,1)
