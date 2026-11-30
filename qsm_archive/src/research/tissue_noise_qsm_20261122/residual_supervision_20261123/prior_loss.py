"""Deep supervision at the output of the signed learned residual, before physical data consistency."""
import math

import torch

from train_scratch import avg, center, objective as original_objective

DELTA_WEIGHT = 0.30
NULL_WEIGHT = 0.10


def prior_losses(prior, sample):
    mask, core = sample['mask'].float(), sample['core'].float()
    referenced = center(prior.float(), sample['reference'].float())
    # ScratchData's fixed four views: A0, A+delta, B0, B+delta.
    delta = sample['delta']
    errors = (referenced[[1,3]] - referenced[[0,2]] - delta).abs()
    scale = delta.abs().amax().clamp_min(.016)
    signal = (avg(errors, core).mean() + .15*avg(errors, mask).mean()) / scale
    # The zero-injection pair has identical background, field and magnitude before adding independent noise.
    drift = (referenced[2:3] - referenced[0:1]).abs()
    null = (.7*avg(drift, mask).mean() + .3*avg(drift, core).mean()) / .03
    return signal, null


def objective(model, sample):
    # Invoke the unchanged original objective and capture the attached prior from that same forward.
    def with_prior(*args, auxiliary):
        nonlocal prior
        out = model(*args, auxiliary=auxiliary, stages=True)
        prior = out['prior']
        return out
    prior = None
    base_loss, parts = original_objective(with_prior, sample)
    signal, null = prior_losses(prior, sample)
    loss = base_loss + DELTA_WEIGHT*signal
    if model.training_arm == 'repeat':
        loss = loss + NULL_WEIGHT*null
    return loss, dict(**parts, base_objective=base_loss, prior_delta=signal, prior_null=null)


@torch.inference_mode()
def evaluate(model, development, seed, count):
    model.eval()
    terms, totals = {}, []
    for index in range(count):
        loss, parts = objective(model, development.get(seed,index))
        totals.append(float(loss))
        for name, value in parts.items():
            terms.setdefault(name, []).append(float(value))
    if not all(map(math.isfinite, totals)):
        raise FloatingPointError('Nonfinite development loss')
    return sum(totals)/count, {k:sum(v)/count for k,v in terms.items()}
