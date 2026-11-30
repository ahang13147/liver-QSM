"""Quantitative losses; no perceptual/GAN score or clinical pseudo-gold label."""
import math
import torch
from torch.nn import functional as F


def mean_mask(value, mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


def highpass_error(error, body):
    kernel = tuple(min(n if n%2 else n-1,k) for n,k in zip(error.shape[-3:],(7,7,3)))
    kernel = tuple(max(1,n) for n in kernel)
    padding = tuple(n//2 for n in kernel)
    numerator = F.avg_pool3d(error*body,kernel,stride=1,padding=padding,count_include_pad=False)
    denominator = F.avg_pool3d(body,kernel,stride=1,padding=padding,count_include_pad=False)
    return (error-numerator/denominator.clamp_min(1e-6))*body


def endpoint_loss(prediction, truth, masks, spacing, dipole=None):
    error = prediction.float()-truth.float()
    squared = error.square()
    terms = {}
    coefficients = dict(body=.5,liver=1.,spleen=.25,lesion=.5)
    normalizer = 0.
    for name,coefficient in coefficients.items():
        terms[name] = mean_mask(squared,masks[name])
        if bool(masks[name].any()):
            normalizer += coefficient
    region = sum(coefficients[k]*terms[k] for k in coefficients)/max(normalizer,1)
    mean_error = .5*(mean_mask(error,masks['liver']).square()+mean_mask(error,masks['spleen']).square())
    gradient = error.new_zeros(())
    for axis,h in enumerate(spacing):
        dim = axis+2
        left = [slice(None)]*5
        right = [slice(None)]*5
        left[dim] = slice(1,None)
        right[dim] = slice(None,-1)
        valid = masks['body'][tuple(left)]*masks['body'][tuple(right)]
        difference = (error[tuple(left)]-error[tuple(right)])/float(h)
        gradient = gradient+mean_mask(difference.square(),valid)/3
    kernel = tuple(min(n,k) for n,k in zip(error.shape[-3:],(16,16,4)))
    numerator = F.avg_pool3d(error*masks['body'],kernel,stride=kernel)
    denominator = F.avg_pool3d(masks['body'],kernel,stride=kernel)
    coarse = mean_mask((numerator/denominator.clamp_min(1e-6)).square(),(denominator>.25).float())
    normal_liver = (masks['liver']>0)&(masks['lesion']<=0)
    hp = highpass_error(error,masks['body'])
    positive = torch.relu(hp[normal_liver]-.1).square()
    # The top-tail term penalizes synthetic false focal excess outside injected
    # lesions. It is not a clinical lesion-detection metric.
    tail = torch.topk(positive,max(1,math.ceil(.02*positive.numel()))).values.mean() if positive.numel() else error.new_zeros(())
    field = error.new_zeros(())
    if dipole is not None:
        field = mean_mask(dipole.forward(error*masks['body']).square(),masks['body'])
    total = region+.25*mean_error+.2*gradient+.2*coarse+.1*tail+.9*field
    components = dict(region=region,organ_mean=mean_error,gradient=gradient,coarse=coarse,
                      focal_tail=tail,field=field,total=total)
    return total,components


@torch.no_grad()
def metrics(prediction, truth, masks):
    error = prediction.float()-truth.float()
    result = {}
    for organ in ('body','liver','spleen','lesion'):
        values = error[masks[organ]>0]
        result[organ+'_voxels'] = values.numel()
        result[organ+'_mae_ppm'] = float(values.abs().mean()) if values.numel() else None
        result[organ+'_bias_ppm'] = float(values.mean()) if values.numel() else None
    liver = error[masks['liver']>0]
    result['liver_p95_abs_error_ppm'] = float(torch.quantile(liver.abs(),.95)) if liver.numel() else None
    valid = (masks['liver']>0)&(masks['lesion']<=0)
    hp = highpass_error(error,masks['body'])[valid]
    result['synthetic_focal_excess_fraction_gt_0p2ppm'] = float((hp>.2).float().mean()) if hp.numel() else None
    result['synthetic_focal_excess_p99_ppm'] = float(torch.quantile(hp,.99)) if hp.numel() else None
    return result
