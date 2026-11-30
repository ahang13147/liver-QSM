"""Physical lesion-to-liver contrast supervision; never used as an input channel."""
import numpy as np
from scipy import ndimage as ndi
import torch


def region_indices(lesion, liver, spacing_mm):
    lesion, liver = np.asarray(lesion, bool), np.asarray(liver, bool)
    assert lesion.ndim == 3 and lesion.shape == liver.shape
    assert len(spacing_mm) == 3 and all(float(x) > 0 for x in spacing_mm)
    labels, count = ndi.label(lesion)
    regions = []
    for component in range(1, count + 1):
        component_mask = labels == component
        distance = ndi.distance_transform_edt(~component_mask, sampling=spacing_mm)
        ring = (distance > 0) & (distance <= 4.0) & liver & ~lesion
        if np.count_nonzero(ring) >= 10:
            regions.append((np.flatnonzero(component_mask), np.flatnonzero(ring)))
    return regions, int(count), int(count - len(regions))


def signed_contrast_errors(prediction, truth, regions):
    assert prediction.shape == truth.shape and prediction.shape[:2] == (1, 1)
    predicted, target = prediction.float().reshape(-1), truth.float().reshape(-1)
    errors = []
    for lesion, ring in regions:
        lesion = torch.as_tensor(lesion, device=prediction.device, dtype=torch.long)
        ring = torch.as_tensor(ring, device=prediction.device, dtype=torch.long)
        errors.append((predicted[lesion] - target[lesion]).mean()
                      - (predicted[ring] - target[ring]).mean())
    return errors


def contrast_loss(prediction, truth, regions):
    errors = signed_contrast_errors(prediction, truth, regions)
    if not errors:
        return prediction.float().reshape(-1)[:1].sum() * 0
    return torch.stack(errors).square().mean()
