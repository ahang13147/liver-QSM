# Field/magnitude inversion to frozen N00

Mixed field/magnitude reconstruction; noise and background handling; known increments; background geometry E1 and EC1 continuation. The N00 controller comparator freezes EC1-N; NB3-N is a different earlier experiment.

Experiments: FM2, NB3, RI1, RI2, BG1, EC1

## Algorithm and configuration

- [research/fieldmag_round2_20261112/models_r2.py](../src/research/fieldmag_round2_20261112/models_r2.py)
- [research/fieldmag_round2_20261112/train_r2.py](../src/research/fieldmag_round2_20261112/train_r2.py)
- [research/real_increment_pilot_20261112/ri_data.py](../src/research/real_increment_pilot_20261112/ri_data.py)
- [research/real_increment_pilot_20261112/train_ri.py](../src/research/real_increment_pilot_20261112/train_ri.py)
- [research/real_increment_mechanism_r2_20261112/loss_ni.py](../src/research/real_increment_mechanism_r2_20261112/loss_ni.py)
- [research/real_increment_mechanism_r2_20261112/train_ni.py](../src/research/real_increment_mechanism_r2_20261112/train_ni.py)
- [research/background_geometry_20261113/model_bg.py](../src/research/background_geometry_20261113/model_bg.py)
- [research/background_geometry_20261113/data_bg.py](../src/research/background_geometry_20261113/data_bg.py)
- [research/background_geometry_20261113/train_bg.py](../src/research/background_geometry_20261113/train_bg.py)
- [research/e1_continuation_20261113/model_e1.py](../src/research/e1_continuation_20261113/model_e1.py)
- [research/e1_continuation_20261113/data_e1.py](../src/research/e1_continuation_20261113/data_e1.py)
- [research/e1_continuation_20261113/train_e1.py](../src/research/e1_continuation_20261113/train_e1.py)
- [research/e1_continuation_20261113/noise_e1.py](../src/research/e1_continuation_20261113/noise_e1.py)
- [research/fieldmag_round2_20261112/r2_common.py](../src/research/fieldmag_round2_20261112/r2_common.py)
- [research/fieldmag_round2_20261112/plan_r2.json](../src/research/fieldmag_round2_20261112/plan_r2.json)
- [research/real_increment_pilot_20261112/ri_common.py](../src/research/real_increment_pilot_20261112/ri_common.py)
- [research/real_increment_pilot_20261112/plan_ri.json](../src/research/real_increment_pilot_20261112/plan_ri.json)
- [research/real_increment_mechanism_r2_20261112/common_ni.py](../src/research/real_increment_mechanism_r2_20261112/common_ni.py)
- [research/real_increment_mechanism_r2_20261112/plan_ni.json](../src/research/real_increment_mechanism_r2_20261112/plan_ni.json)
- [research/background_geometry_20261113/common_bg.py](../src/research/background_geometry_20261113/common_bg.py)
- [research/background_geometry_20261113/plan_bg.json](../src/research/background_geometry_20261113/plan_bg.json)
- [research/e1_continuation_20261113/common_e1.py](../src/research/e1_continuation_20261113/common_e1.py)
- [research/e1_continuation_20261113/plan_e1.json](../src/research/e1_continuation_20261113/plan_e1.json)

## Aggregate results

- [research/e1_continuation_20261113/analysis_20261114_0954/synthetic_seed_means_all.csv](../aggregates/research/e1_continuation_20261113/analysis_20261114_0954/synthetic_seed_means_all.csv)
- [research/e1_continuation_20261113/analysis_20261114_0954/real_increment_seed_means_all.csv](../aggregates/research/e1_continuation_20261113/analysis_20261114_0954/real_increment_seed_means_all.csv)

[Source and checkpoint digests](unrolled-n00.json)
