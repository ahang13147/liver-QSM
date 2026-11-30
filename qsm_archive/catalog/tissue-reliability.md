# Reliability maps and new tissue/noise inversion

Local reliability, frozen-N00 correction and independently initialized tissue/noise inversion. Signal-floor control supplies the registered base for tissue probability ablations.

Experiments: LR, Frozen N00 reliability, Tissue scratch S01/S02, oracle

## Algorithm and configuration

- [research/local_reliability_qsm/model_lr.py](../src/research/local_reliability_qsm/model_lr.py)
- [research/local_reliability_qsm/train_lr.py](../src/research/local_reliability_qsm/train_lr.py)
- [research/local_reliability_qsm/data_lr.py](../src/research/local_reliability_qsm/data_lr.py)
- [research/frozen_n00_reliability_20261122/frozen_model.py](../src/research/frozen_n00_reliability_20261122/frozen_model.py)
- [research/frozen_n00_reliability_20261122/maps_frozen.py](../src/research/frozen_n00_reliability_20261122/maps_frozen.py)
- [research/frozen_n00_reliability_20261122/train_frozen.py](../src/research/frozen_n00_reliability_20261122/train_frozen.py)
- [research/tissue_noise_qsm_20261122/scratch_model.py](../src/research/tissue_noise_qsm_20261122/scratch_model.py)
- [research/tissue_noise_qsm_20261122/scratch_data.py](../src/research/tissue_noise_qsm_20261122/scratch_data.py)
- [research/tissue_noise_qsm_20261122/train_scratch.py](../src/research/tissue_noise_qsm_20261122/train_scratch.py)
- [research/tissue_noise_qsm_20261122/signal_floor_control/scratch_model.py](../src/research/tissue_noise_qsm_20261122/signal_floor_control/scratch_model.py)
- [research/tissue_noise_qsm_20261122/signal_floor_control/scratch_data.py](../src/research/tissue_noise_qsm_20261122/signal_floor_control/scratch_data.py)
- [research/tissue_noise_qsm_20261122/signal_floor_control/train_scratch.py](../src/research/tissue_noise_qsm_20261122/signal_floor_control/train_scratch.py)
- [research/tissue_noise_qsm_20261122/oracle_20261122/oracle_model.py](../src/research/tissue_noise_qsm_20261122/oracle_20261122/oracle_model.py)

## Aggregate results

- [research/tissue_noise_qsm_20261122/results/two_gpu_summary.csv](../aggregates/research/tissue_noise_qsm_20261122/results/two_gpu_summary.csv)

[Source and checkpoint digests](tissue-reliability.json)
