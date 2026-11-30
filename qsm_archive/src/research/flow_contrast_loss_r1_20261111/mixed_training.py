"""Matched finite-budget data pilot; endpoint-parameterized CFM is unchanged."""
from pathlib import Path
from dataclasses import replace
import copy
import hashlib
import math
import random
import sys
import torch

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
for name in ['flow_v2_20261105', 'flow_quality_teacher_20261107']:
    sys.path.insert(0, str(BASE/name))
from teacher_model import QualityTeacher, boundary_mixture_time, sample_teacher
from teacher_training import HybridLoader, evaluate, state_digest
from orientation import reorient_tensor, reorient_geometry, reorient_metadata
from v2_model import make_noise
from v2_physics import Dipole
from v2_loss import endpoint_loss
from v2_common import read, write, digest
from manufactured_data import load_inputs, load_supervision, training_records
from bridge_objective import bridge, manufactured_objective
from matched_schedule import schedule


def reorient_pair(inputs, targets, index):
    """Passive coordinate change, including complex echoes; never conjugate them."""
    row = reorient_metadata(dict(shape=list(inputs.body.shape[-3:]),
                                spacing_mm=inputs.spacing_mm, b0=inputs.b0), index)
    values = {name: reorient_tensor(getattr(inputs, name), index)
              for name in ['field', 'raw', 'echoes', 'body']}
    transformed = replace(inputs, **values, geometry=reorient_geometry(inputs.geometry, index),
                          spacing_mm=tuple(row['spacing_mm']), b0=tuple(row['b0']))
    targets = replace(targets, **{name: reorient_tensor(getattr(targets, name), index)
                                 for name in ['chi', 'source_body', 'reference', 'unit',
                                              'core', 'control', 'delta_chi']})
    assert torch.equal(transformed.field[:, 4:5], transformed.body)
    return transformed, targets


class MixedLoader:
    def __init__(self, index, legacy_manifest, paired_manifest, device='cuda'):
        self.index = index
        self.device = device
        self.legacy = HybridLoader(paired_manifest)
        self.legacy_rows = {r['case']: r for r in legacy_manifest['train']}
        self.rows = {kind: {(r['world'], r['amplitude_ppm']): r
                           for r in training_records(index, kind)} for kind in ['simple', 'freeform']}
        assert self.rows['simple'].keys() == self.rows['freeform'].keys()
        self.world_root = BASE/'flow_freeform_worlds_20261108'

    def draws(self, seed, updates):
        return schedule(seed, updates, sorted(self.legacy_rows), sorted(self.rows['simple']))

    def load(self, arm, draw):
        assert arm in ['replay', 'simple', 'freeform']
        orientation = random.Random(draw['orientation_seed']).randrange(16)
        if arm != 'replay' and draw['synthetic_slot']:
            record = self.rows[arm][tuple(draw['paired_key'])]
            assert record['split'] == 'train'
            inputs = load_inputs(self.world_root, record, self.device)
            targets = load_supervision(self.world_root, record, inputs)
            inputs, targets = reorient_pair(inputs, targets, orientation)
            return dict(case=record['case'], origin='manufactured', inputs=inputs,
                        targets=targets, truth=targets.chi, arguments=inputs.teacher_arguments(),
                        spacing_mm=inputs.spacing_mm, b0=inputs.b0, orientation=orientation)
        row = self.legacy_rows[draw['legacy_case']]
        field, raw, truth, masks, geometry, acquisition, row = self.legacy.load_hybrid(row, orientation)
        return dict(case=row['case'], origin='legacy', truth=truth, masks=masks,
                    arguments=dict(field=field, raw=raw, body=masks['body'], geometry=geometry, acquisition=acquisition),
                    spacing_mm=row['spacing_mm'], b0=row['b0'], orientation=orientation)


def initialize(plan, seed, device='cuda'):
    spec = plan['initial_checkpoints'][str(seed)]
    path = BASE/spec['path']
    assert digest(path) == spec['sha256']
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['arm'] == 'field_only' and checkpoint['seed'] == seed and checkpoint['uses_ema']
    model = QualityTeacher(width=plan['width'], conditioning='field_only', checkpoint_blocks=True)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
    return model, ema, optimizer, state_digest(model)


def update(model, ema, optimizer, batch, draw, plan, time_override=None):
    step = draw['step']
    assert 0 <= step < plan['updates']
    model.train()
    optimizer.zero_grad(set_to_none=True)
    truth = batch['truth']
    args = batch['arguments']
    mask = args['body']
    time_generator = torch.Generator(device=truth.device).manual_seed(draw['time_seed'])
    noise_generator = torch.Generator(device=truth.device).manual_seed(draw['latent_seed'])
    u = torch.rand((len(truth),), device=truth.device, generator=time_generator)
    t = boundary_mixture_time(u, plan['boundary_fraction'])
    if time_override is not None:
        t = torch.full_like(t, time_override)
    noise = make_noise(truth.shape, mask, noise_generator, plan['noise_sigma_ppm'], 'multiscale')
    z0 = (args['field'][:, :1]+noise)*mask
    state = bridge(z0, truth, t, mask)
    if step < plan['warmup_updates']:
        lr = plan['learning_rate']*(step+1)/plan['warmup_updates']
    else:
        fraction = (step-plan['warmup_updates'])/max(1, plan['updates']-plan['warmup_updates']-1)
        lr = plan['minimum_learning_rate']+.5*(plan['learning_rate']-plan['minimum_learning_rate'])*(1+math.cos(math.pi*fraction))
    for group in optimizer.param_groups:
        group['lr'] = lr
    operator = Dipole(truth.shape[-3:], batch['spacing_mm'], batch['b0'], device=truth.device)
    with torch.autocast(truth.device.type, dtype=torch.bfloat16, enabled=truth.is_cuda):
        prediction = model(state, time=t, **args)
    if batch['origin'] == 'manufactured':
        loss, parts = manufactured_objective(prediction, batch['targets'], batch['inputs'], operator, contrast_weight=plan.get('contrast_weight', 0.))
    else:
        loss, parts = endpoint_loss(prediction, truth, batch['masks'], batch['spacing_mm'], operator)
    assert torch.isfinite(loss), batch['case']
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), plan['gradient_clip_norm'], error_if_nonfinite=True))
    optimizer.step()
    decay = min(plan['ema_decay_maximum'], 1-1/(step+2))
    with torch.no_grad():
        for target, current in zip(ema.parameters(), model.parameters()):
            target.lerp_(current, 1-decay)
        for target, current in zip(ema.buffers(), model.buffers()):
            target.copy_(current)
    record = dict(step=step, case=batch['case'], origin=batch['origin'], orientation=batch['orientation'],
                  time=float(t), learning_rate=lr, loss=float(loss.detach()), gradient_norm=norm,
                  components={k: float(v.detach()) for k, v in parts.items()})
    # The stochastic trace excludes input/truth values: B and C must share it.
    trace = hashlib.sha256(bytes([batch['orientation']])+u.cpu().numpy().tobytes()+t.cpu().numpy().tobytes()
                           +noise_generator.get_state().cpu().numpy().tobytes()).hexdigest()
    optimizer.zero_grad(set_to_none=True)
    return record, trace


__all__ = ['ROOT', 'BASE', 'MixedLoader', 'reorient_pair', 'initialize', 'update', 'QualityTeacher',
           'sample_teacher', 'evaluate', 'read', 'write', 'digest', 'state_digest']
