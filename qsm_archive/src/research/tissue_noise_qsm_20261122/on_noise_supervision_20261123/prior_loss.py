"""Deep supervision at the output of the signed learned residual, before physical data consistency."""
import math

import torch

from gate_model import RPS, archived_module
from train_scratch import objective as original_objective

ARCHIVED_LOSS_SHA256 = 'bdf3094318ab6e6a8522ca80763c689737970f3a27629384b81926f158fcdf1b'
archived_loss = archived_module('previous_prior_loss', RPS/'prior_loss.py', ARCHIVED_LOSS_SHA256)
DELTA_WEIGHT = archived_loss.DELTA_WEIGHT
prior_losses = archived_loss.prior_losses
NULL_CAP = 0.20
SATURATION_PPM = 0.018


def null_weight(arm, noise_rms):
    if arm == 'signal':
        return 0.
    if arm != 'adaptive' or not math.isfinite(noise_rms) or noise_rms < 0:
        raise ValueError((arm, noise_rms))
    return NULL_CAP * min(float(noise_rms) / SATURATION_PPM, 1.)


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
    weight = null_weight(model.training_arm, sample['rms'])
    loss = loss + weight*null
    return loss, dict(**parts, base_objective=base_loss, prior_delta=signal, prior_null=null,
                      null_weight=prior.new_tensor(weight), weighted_null=weight*null)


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
