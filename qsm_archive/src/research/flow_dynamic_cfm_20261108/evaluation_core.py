"""Frozen-draw evaluation and fixed views; no checkpoint or sampler selection."""
from contextlib import nullcontext
import numpy as np
import torch
import teacher_training as training
import reference_budget as reference


def precision(tensor):
    return torch.autocast('cuda', dtype=torch.bfloat16) if tensor.is_cuda else nullcontext()


@torch.no_grad()
def ensemble(predict, noise_factory, truth, masks, row, loader, draws, progress=None):
    assert draws >= 2
    mean = torch.zeros_like(truth)
    m2 = torch.zeros_like(truth)
    individuals = []
    for draw in range(draws):
        noise = noise_factory(draw)
        with precision(truth):
            output = predict(noise)
        assert output.shape == truth.shape and torch.isfinite(output).all(), row['case']
        assert not output[masks['body'] <= 0].any(), row['case']
        delta = output - mean
        mean += delta / (draw + 1)
        m2 += delta * (output - mean)
        individuals.append(dict(training.measure(output, truth, masks, row, loader), draw=draw))
        if progress:
            progress(draw=draw + 1)
    std = (m2 / (draws - 1)).clamp_min(0).sqrt()
    variability = dict(case=row['case'], patient_key=row['patient_key'],
        body_mean_sample_std_ppm=float(std[masks['body'] > 0].mean()),
        liver_mean_sample_std_ppm=float(std[masks['liver'] > 0].mean()))
    return mean, training.measure(mean, truth, masks, row, loader), individuals, variability


@torch.no_grad()
def evaluate_case(models, data, row, loader, plan, progress=None):
    """Same numerical operations as training.evaluate, with outputs for fixed views."""
    field, raw, truth, masks, geometry, acquisition, _ = data
    outputs, results = {}, {}
    for arm in plan['arms']:
        model = models[arm]
        with precision(truth):
            cached = model.encode_condition(field, raw, masks['body'], geometry, acquisition)
        for nfe in plan['later_diagnostics_nfe']:
            key = f'{arm}_{nfe}'
            def predict(noise):
                return training.sample_teacher(model, field, raw, masks['body'], geometry,
                    acquisition, noise, nfe=nfe, solver='heun', cached=cached)
            def noise_factory(draw):
                return training.fixed_noise(row, masks['body'], draw, plan)
            mean, record, individuals, variability = ensemble(predict, noise_factory,
                truth, masks, row, loader, plan['evaluation_draws'],
                (lambda **kw: progress(variant=key, **kw)) if progress else None)
            results[key] = dict(record=record, individual_samples=individuals, variability=variability)
            if nfe == plan['evaluation_nfe']:
                outputs[arm] = mean
        del cached
    old = models['v2']
    with precision(truth):
        cached = reference.CachedModel(old, old.encode_condition(field, geometry))
        output = reference.sample(cached, field, geometry,
            reference.fixed_noise(row, masks['body'], 0, .05, 'white'), nfe=2, solver='euler')
    assert torch.isfinite(output).all() and not output[masks['body'] <= 0].any()
    outputs['v2_two'] = output
    results['v2_two'] = dict(record=training.measure(output, truth, masks, row, loader))
    for name, sigma, kind in [('v2_multi', .3, 'multiscale'), ('v2_white', .05, 'white')]:
        def predict(noise):
            return reference.sample(cached, field, geometry, noise, nfe=63, solver='heun')
        def noise_factory(draw):
            return reference.fixed_noise(row, masks['body'], draw, sigma, kind)
        mean, record, individuals, variability = ensemble(predict, noise_factory,
            truth, masks, row, loader, 4,
            (lambda **kw: progress(variant=name, **kw)) if progress else None)
        outputs[name] = mean
        results[name] = dict(record=record, individual_samples=individuals, variability=variability)
    return outputs, results


def aggregate(cases):
    keys = list(cases[0])
    assert all(list(case) == keys for case in cases)
    results = {}
    for key in keys:
        rows = [case[key] for case in cases]
        result = training.summarize([row['record'] for row in rows])
        if 'individual_samples' in rows[0]:
            result.update(individual_samples=training.summarize([
                r for row in rows for r in row['individual_samples']]),
                variability=[row['variability'] for row in rows])
        results[key] = result
    return results


def compare_metrics(actual, expected, ppm_tolerance, focal_tolerance, per_case=False):
    """Report each difference; failure must prevent acceptance, not erase outputs."""
    if per_case:
        a = {r['case']: r for r in actual['records']}
        b = {r['case']: r for r in expected['records']}
        assert len(a) == len(actual['records']) and len(b) == len(expected['records']), 'Duplicate case records'
    else:
        a, b = {'patient_means': actual['patient_means']}, {'patient_means': expected['patient_means']}
    assert a.keys() == b.keys()
    checks = []
    for key in sorted(a):
        for metric in reference.METRICS:
            left, right = a[key][metric], b[key][metric]
            tolerance = focal_tolerance if metric == 'synthetic_focal_excess_fraction_gt_0p2ppm' else ppm_tolerance
            if left is None or right is None:
                difference, passed = None, left is right
            else:
                difference = abs(left - right)
                passed = bool(np.isfinite(difference) and difference <= tolerance)
            checks.append(dict(item=key, metric=metric, absolute_difference=difference,
                tolerance=tolerance, passed=passed))
    return checks


def compare_draws(actual, expected, tolerance=1e-5):
    def indexed(summary):
        rows = summary['records']
        keys = [(r['case'], r['draw']) for r in rows]
        assert len(set(keys)) == len(rows), 'Duplicate case/draw records'
        return dict(records=[dict(r, case=f"{r['case']}::draw{r['draw']}") for r in rows])
    return compare_metrics(indexed(actual), indexed(expected), tolerance, tolerance, per_case=True)


def compare_variability(actual, expected, tolerance=1e-6):
    a, b = ({r['case']: r for r in rows} for rows in [actual, expected])
    assert len(a) == len(actual) and len(b) == len(expected) and a.keys() == b.keys()
    checks = []
    for case in sorted(a):
        for metric in ['body_mean_sample_std_ppm', 'liver_mean_sample_std_ppm']:
            difference = abs(a[case][metric] - b[case][metric])
            checks.append(dict(item=case, metric=metric, absolute_difference=difference,
                tolerance=tolerance, passed=bool(np.isfinite(difference) and difference <= tolerance)))
    return checks


def choose_plane(masks):
    lesion = masks['lesion'][0, 0].detach().cpu().numpy() > 0
    liver = masks['liver'][0, 0].detach().cpu().numpy() > 0
    return int(np.argmax((lesion if lesion.any() else liver).sum((0, 1))))


def render(path, selected, row, seed, truth, masks, outputs, view):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    z = choose_plane(masks)
    target = truth[0, 0, :, :, z].detach().cpu().numpy().T
    body = masks['body'][0, 0, :, :, z].detach().cpu().numpy().T > 0
    liver = masks['liver'][0, 0, :, :, z].detach().cpu().numpy().T > 0
    lesion = masks['lesion'][0, 0, :, :, z].detach().cpu().numpy().T > 0
    keys = ['v2_two', 'v2_multi', 'v2_white', 'static', 'dynamic']
    labels = ['Manufactured truth', 'V2: white, 2 calls', 'V2: multi, 4 x 63',
        'V2: white, 4 x 63', 'Static physics, 4 x 63', 'Dynamic physics, 4 x 63']
    arrays = [target] + [outputs[k][0, 0, :, :, z].detach().cpu().numpy().T for k in keys]
    cmap = plt.get_cmap('coolwarm').copy()
    cmap.set_bad('#151515')
    fig, axes = plt.subplots(2, 6, figsize=(21, 7), layout='constrained')
    try:
        for i, (array, label) in enumerate(zip(arrays, labels)):
            top = axes[0, i].imshow(np.ma.array(array, mask=~body), origin='lower', cmap=cmap,
                vmin=view['chi_range_ppm'][0], vmax=view['chi_range_ppm'][1])
            axes[0, i].set_title(label, fontsize=10)
            if i == 0:
                axes[1, i].imshow(liver, origin='lower', cmap='gray', vmin=0, vmax=1)
                axes[1, i].set_title('Liver; lesion outline', fontsize=10)
            else:
                bottom = axes[1, i].imshow(np.ma.array(array-target, mask=~body), origin='lower',
                    cmap=cmap, vmin=view['error_range_ppm'][0], vmax=view['error_range_ppm'][1])
                axes[1, i].set_title('Prediction minus truth [ppm]', fontsize=10)
            for axis in axes[:, i]:
                axis.set_xticks([])
                axis.set_yticks([])
                if lesion.any():
                    axis.contour(lesion, levels=[.5], colors=['#f4cf35'], linewidths=.5)
        fig.colorbar(top, ax=list(axes[0]), fraction=.015, pad=.01, label='Susceptibility [ppm]')
        fig.colorbar(bottom, ax=list(axes[1, 1:]), fraction=.015, pad=.01, label='Error [ppm]')
        fig.suptitle(f"{selected['label']} | {row['scenario']} | seed {seed} | z={z} | fixed planes and ranges")
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)
    return dict(case=row['case'], plane_z=z, figure=path.name, sha256=training.digest(path))
