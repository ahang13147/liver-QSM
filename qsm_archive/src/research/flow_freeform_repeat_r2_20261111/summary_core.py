"""Paired patient weighting and explicit missing data for repeat diagnostics."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'flow_paired_repeat_20261108'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'flow_v2_20261105'))
from repeat_core import metric_inputs, measure


def patient_summary(rows, metric):
    patients = {}
    for row in rows:
        patients.setdefault(row['patient_key'], {}).setdefault((row['first'], row['second']), []).append(row.get(metric))
    values = {}
    missing = []
    for patient, pairs in patients.items():
        all_values = [v for group in pairs.values() for v in group]
        if any(v is None or not np.isfinite(v) for v in all_values):
            missing.append(patient)
        else:
            values[patient] = float(np.mean([np.mean(v) for v in pairs.values()]))
    return dict(mean=float(np.mean(list(values.values()))) if values else None, patient_values=values,
                patients=len(values), expected_patients=len(patients), omitted_incomplete_patients=sorted(missing),
                pair_counts={p: len(v) for p, v in patients.items()})


def summarize(records, arms, expected_patients):
    rows = []
    comparisons = []
    for statistic in ['four_draw_mean', 'individual_draws']:
        for support, reference in [('input_support', 'new_fat'), ('full_anatomy', 'new_fat'), ('input_support', 'legacy_fat')]:
            for metric in ['liver_spatial_mae_ppm', 'liver_mean_abs_difference_ppm', 'raw_unreferenced_liver_spatial_mae_ppm']:
                summaries = {}
                for arm in arms:
                    selected = [r for r in records if (r['statistic'], r['support'], r['reference'], r['arm']) == (statistic, support, reference, arm)]
                    assert {r['patient_key'] for r in selected} == set(expected_patients)
                    summaries[arm] = patient_summary(selected, metric)
                    rows.append(dict(statistic=statistic, support=support, reference=reference, metric=metric, arm=arm, **summaries[arm]))
                for arm in arms[1:]:
                    a, b = summaries[arm]['patient_values'], summaries['initial']['patient_values']
                    common = sorted(set(a) & set(b))
                    comparisons.append(dict(statistic=statistic, support=support, reference=reference, metric=metric,
                                            arm=arm, baseline='initial', matched_patients=common,
                                            mean_paired_difference=float(np.mean([a[p]-b[p] for p in common])) if common else None))
    return dict(summaries=rows, paired_comparisons=comparisons, clinical_accuracy_established=False,
                draws_are_not_independent_patients=True, zero_map_has_perfect_repeatability=True)


__all__ = ['metric_inputs', 'measure', 'patient_summary', 'summarize']
