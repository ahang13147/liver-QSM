"""Anatomy-free supervision for endpoint-parameterized conditional flow matching."""
import torch
from torch.nn import functional as F


def weight(t,like):
    assert t.shape==(len(like),) and torch.isfinite(t).all() and bool(((t>=0)&(t<1)).all())
    return t.reshape(-1,1,1,1,1)


def bridge(z0,truth,t,body):
    assert z0.shape==truth.shape==body.shape and bool((body.sum((-3,-2,-1))>0).all())
    w=weight(t,z0)
    return ((1-w)*z0+w*truth)*body


def velocity(endpoint,state,t,body):
    assert endpoint.shape==state.shape==body.shape
    return ((endpoint-state)/(1-weight(t,state)))*body


def average(value,mask):
    assert value.shape==mask.shape and bool(mask.any())
    return (value*mask).sum()/mask.sum()


def manufactured_objective(prediction,supervision,inputs,operator,contrast_weight=0.):
    """Primary MSE equals (1-t)^2 weighted CFM velocity error along the bridge.

    Additional fixed spatial/physical terms are supervised regularizers. No
    clinical organ labels or hidden target features are supplied to the model.
    Contrast supervision is separately switchable, off in the data-only arms.
    """
    assert operator is not None and contrast_weight>=0
    body=inputs.body*supervision.source_body
    error=(prediction.float()-supervision.chi.float())
    primary=average(error.square(),body)
    gradient=error.new_zeros(())
    for i,h in enumerate(inputs.spacing_mm):
        left=[slice(None)]*5;right=list(left);left[i+2]=slice(1,None);right[i+2]=slice(None,-1)
        valid=body[tuple(left)]*body[tuple(right)]
        if bool(valid.any()):gradient+=average(((error[tuple(left)]-error[tuple(right)])/float(h)).square(),valid)/3
    kernel=tuple(min(n,k) for n,k in zip(error.shape[-3:],(16,16,4)))
    numerator=F.avg_pool3d(error*body,kernel,stride=kernel)
    denominator=F.avg_pool3d(body,kernel,stride=kernel)
    valid=(denominator>.25).float()
    coarse=average((numerator/denominator.clamp_min(1e-6)).square(),valid) if bool(valid.any()) else error.new_zeros(())
    field=average(operator.forward(error*body).square(),body)
    contrast=(average(error,supervision.core*body)-average(error,supervision.control*body)).square()
    loss=primary+.2*gradient+.2*coarse+.9*field+contrast_weight*contrast
    return loss,dict(weighted_cfm_endpoint=primary,gradient=gradient,coarse=coarse,field=field,contrast=contrast,total=loss)
