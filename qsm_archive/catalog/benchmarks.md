# Frozen test sets and original-method comparator provenance

v1 benchmark, v2 comparisons and original-algorithm source digests for TKD, iLSQR, MEDI, STAR-QSM, xQSM and Diffusion-QSM. Institution-supplied cases and the corresponding split or image manifests are kept with the lab. Absolute truth and known-increment scores answer different questions.

Experiments: FM1, QSM-EV2, BASE-XQSM, BASE-TKD

## Algorithm and configuration

- [research/fieldmag_benchmark_20261112/metrics.py](../src/research/fieldmag_benchmark_20261112/metrics.py)
- [research/fieldmag_benchmark_20261112/physics.py](../src/research/fieldmag_benchmark_20261112/physics.py)
- [research/fieldmag_benchmark_20261112/models.py](../src/research/fieldmag_benchmark_20261112/models.py)
- [research/fieldmag_benchmark_20261112/train.py](../src/research/fieldmag_benchmark_20261112/train.py)
- [research/eval_v2_20261117/runtime/metrics_v2.py](../src/research/eval_v2_20261117/runtime/metrics_v2.py)
- [research/eval_v2_20261117/runtime/evaluate_v2.py](../src/research/eval_v2_20261117/runtime/evaluate_v2.py)
- [research/eval_v2_20261117/runtime/predict_v2.py](../src/research/eval_v2_20261117/runtime/predict_v2.py)
- [research/fieldmag_benchmark_20261112/common.py](../src/research/fieldmag_benchmark_20261112/common.py)
- [research/eval_v2_20261117/runtime/common_v2.py](../src/research/eval_v2_20261117/runtime/common_v2.py)

## Aggregate results

- [research/advisor_originals_20261122/report/v1_groups.csv](../aggregates/research/advisor_originals_20261122/report/v1_groups.csv)
- [research/advisor_originals_20261122/report/v2_complete_strata.csv](../aggregates/research/advisor_originals_20261122/report/v2_complete_strata.csv)

[Source and checkpoint digests](benchmarks.json)
