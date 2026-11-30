# Physical initialization ablation

The ON gate is retained; one arm adjusts initialization regularization and the other changes noise mixing. Stage readouts isolate initialization, learned residual and final physical consistency.

Experiments: PIA-REG, PIA-MIX

## Algorithm and configuration

- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/gate_model.py](../src/research/tissue_noise_qsm_20261122/initial_ablation_20261123/gate_model.py)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/gate_train.py](../src/research/tissue_noise_qsm_20261122/initial_ablation_20261123/gate_train.py)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/protocol.json](../src/research/tissue_noise_qsm_20261122/initial_ablation_20261123/protocol.json)

## Aggregate results

- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/comparison/stage_summary.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/comparison/stage_summary.csv)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/mix/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/mix/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/reg/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/reg/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/mix/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/mix/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/reg/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/frozen/reg/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/report/paired_contrasts.csv](../aggregates/research/tissue_noise_qsm_20261122/initial_ablation_20261123/results/report/paired_contrasts.csv)

[Source and checkpoint digests](pia.json)
