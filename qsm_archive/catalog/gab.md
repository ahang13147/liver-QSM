# Tissue-probability multiplication

Same auxiliary tissue supervision; the signed residual is multiplied by the learned tissue-probability factor in ON and uses a factor of one in OFF. The stored protocol and three-stage outputs specify the exact comparison.

Experiments: GAB-ON, GAB-OFF

## Algorithm and configuration

- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/gate_model.py](../src/research/tissue_noise_qsm_20261122/gate_ablation_20261122/gate_model.py)
- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/gate_train.py](../src/research/tissue_noise_qsm_20261122/gate_ablation_20261122/gate_train.py)
- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/protocol.json](../src/research/tissue_noise_qsm_20261122/gate_ablation_20261122/protocol.json)

## Aggregate results

- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/stages/comparison/stage_summary.csv](../aggregates/research/tissue_noise_qsm_20261122/gate_ablation_20261122/stages/comparison/stage_summary.csv)
- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/results/frozen/full_metrics.csv](../aggregates/research/tissue_noise_qsm_20261122/gate_ablation_20261122/results/frozen/full_metrics.csv)
- [research/tissue_noise_qsm_20261122/gate_ablation_20261122/results/frozen/paired_weak.csv](../aggregates/research/tissue_noise_qsm_20261122/gate_ablation_20261122/results/frozen/paired_weak.csv)

[Source and checkpoint digests](gab.json)
