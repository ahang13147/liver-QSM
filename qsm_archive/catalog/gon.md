# Residual and adaptive null supervision on GAB-ON

Return to the GAB-ON operator, retaining known-increment supervision after residual correction. ADAPTIVE additionally weights the zero-injection noise-repeat loss by the measured noise strength. Check weak response and spurious change together.

Experiments: GON-SIGNAL, GON-ADAPTIVE

## Algorithm and configuration

- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/gate_model.py](../src/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/gate_model.py)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/gate_train.py](../src/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/gate_train.py)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/prior_loss.py](../src/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/prior_loss.py)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/protocol.json](../src/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/protocol.json)

## Aggregate results

- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/comparison/stage_summary.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/comparison/stage_summary.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/adaptive/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/adaptive/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/signal/v1/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/signal/v1/summary.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/adaptive/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/adaptive/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/signal/v2/summary.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/frozen/signal/v2/summary.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/report/paired_contrasts.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/report/paired_contrasts.csv)
- [research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/report/endpoint_means.csv](../aggregates/research/tissue_noise_qsm_20261122/on_noise_supervision_20261123/results/report/endpoint_means.csv)

[Source and checkpoint digests](gon.json)
