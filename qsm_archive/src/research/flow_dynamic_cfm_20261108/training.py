"""Matched static/dynamic physics features, with the same supervised CFM objective."""
from pathlib import Path
import copy, hashlib, math, sys
import torch
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
for name in ['flow_v2_20261105', 'flow_quality_teacher_20261107', 'flow_dynamic_physics_20261108']:
    sys.path.insert(0, str(BASE / name))
import teacher_training as teacher
from teacher_training import HybridLoader, state_digest, evaluate, read, write, digest, save
from teacher_training import orientation_index, Dipole, endpoint_loss, boundary_mixture_time, make_noise
from dynamic_teacher import DynamicPhysicsTeacher


def verify():
    release = read(ROOT / 'release.json')
    for name, sha in release['files'].items():
        assert digest(ROOT / name) == sha, name
    for name, sha in release['inherited'].items():
        assert digest(BASE / name) == sha, name
    transfer = read(ROOT / 'input_transfer/complete.json')
    assert transfer['state'] == 'complete' and transfer['all_hashes_verified']
    expected = read(ROOT / 'input_plan.json')['files']
    assert {r['file']: r['sha256'] for r in transfer['files']} == {n: v['sha256'] for n, v in expected.items()}
    _, manifest, paired = teacher.verify()
    plan = read(ROOT / 'plan.json')
    assert digest(BASE / 'flow_v2_20261105/learning_manifest.json') == plan['source_manifest_sha256']
    assert digest(BASE / 'raw_echo_flow_20261107/paired_data/manifest.json') == plan['paired_manifest_sha256']
    assert len(manifest['train']) == 104 and len(manifest['validation']) == 20
    return plan, manifest, paired


def initialize(mode, seed, plan, device='cuda'):
    torch.manual_seed(seed)
    model = DynamicPhysicsTeacher(width=plan['width'], mode=mode, checkpoint_blocks=True)
    initial = state_digest(model)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
    generator = torch.Generator(device=device).manual_seed(seed + 70000)
    return model, ema, optimizer, generator, initial


def training_update(model, ema, optimizer, generator, loader, row, seed, updates, plan, time_override=None):
    model.train(); optimizer.zero_grad(set_to_none=True)
    index = orientation_index(seed, updates)
    field, raw, truth, masks, geometry, acquisition, transformed = loader.load_hybrid(row, index)
    total = plan['epochs'] * 104
    if updates < plan['warmup_updates']:
        lr = plan['learning_rate'] * (updates + 1) / plan['warmup_updates']
    else:
        fraction = (updates - plan['warmup_updates']) / (total - plan['warmup_updates'])
        lr = plan['minimum_learning_rate'] + .5 * (plan['learning_rate'] - plan['minimum_learning_rate']) * (1 + math.cos(math.pi * fraction))
    for group in optimizer.param_groups:
        group['lr'] = lr
    u = torch.rand((1,), device=truth.device, generator=generator)
    t = boundary_mixture_time(u, plan['boundary_fraction'])
    if time_override is not None:
        t = torch.full_like(t, time_override)
    noise = make_noise(truth.shape, masks['body'], generator, plan['noise_sigma_ppm'], 'multiscale')
    z0 = (field[:, :1] + noise) * masks['body']
    weight = t.reshape(-1, 1, 1, 1, 1)
    state = (1 - weight) * z0 + weight * truth
    operator = Dipole(transformed['shape'], transformed['spacing_mm'], transformed['b0'], device=truth.device)
    with torch.autocast(truth.device.type, dtype=torch.bfloat16, enabled=truth.is_cuda):
        prediction = model(state, field, raw, masks['body'], t, geometry, acquisition)
    loss, parts = endpoint_loss(prediction, truth, masks, transformed['spacing_mm'], operator)
    assert torch.isfinite(loss), (row['case'], updates)
    loss.backward()
    if updates < 4:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), plan['gradient_clip_norm'], error_if_nonfinite=True))
    branches = {name: float(getattr(model, name)[0].weight.grad.abs().sum()) for name in ['field_stem', 'raw_stem', 'dynamic_stem']}
    projections = [float(p.weight.grad.abs().sum()) for p in model.dynamic_projection]
    optimizer.step()
    decay = min(plan['ema_decay_maximum'], 1 - 1 / (updates + 2))
    with torch.no_grad():
        for target, current in zip(ema.parameters(), model.parameters()):
            target.lerp_(current, 1 - decay)
        for target, current in zip(ema.buffers(), model.buffers()):
            target.copy_(current)
    record = dict(loss=float(loss.detach()), loss_components={k: float(v.detach()) for k, v in parts.items()},
        gradient_norm=gradient, learning_rate=lr, time=float(t), orientation=index,
        branch_gradient_l1=branches, projection_gradient_l1=projections)
    draw = hashlib.sha256(row['case'].encode() + bytes([index]) + u.cpu().numpy().tobytes() +
                          t.cpu().numpy().tobytes() + generator.get_state().cpu().numpy().tobytes()).hexdigest()
    optimizer.zero_grad(set_to_none=True)
    return record, draw


__all__ = ['ROOT', 'verify', 'HybridLoader', 'initialize', 'training_update', 'evaluate',
           'read', 'write', 'digest', 'save', 'state_digest']
