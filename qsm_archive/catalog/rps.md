# Residual supervision on the MIX route

On the MIX-initialization architecture, supervise injected susceptibility differences after residual correction. REPEAT adds a zero-injection, changed-noise constraint.

Experiments: RPS-DELTA, RPS-REPEAT

## Algorithm and configuration

- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/gate_model.py](../src/research/tissue_noise_qsm_20261122/residual_supervision_20261123/gate_model.py)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/gate_train.py](../src/research/tissue_noise_qsm_20261122/residual_supervision_20261123/gate_train.py)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/prior_loss.py](../src/research/tissue_noise_qsm_20261122/residual_supervision_20261123/prior_loss.py)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/protocol.json](../src/research/tissue_noise_qsm_20261122/residual_supervision_20261123/protocol.json)

## Aggregate results

- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/comparison/stage_summary.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/comparison/stage_summary.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/delta/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/delta/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/repeat/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/repeat/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/delta/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/delta/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/repeat/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/frozen/repeat/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/report/paired_contrasts.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/report/paired_contrasts.csv)
- [research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/report/endpoint_means.csv](../aggregates/research/tissue_noise_qsm_20261122/residual_supervision_20261123/results/report/endpoint_means.csv)

[Source and checkpoint digests](rps.json)
