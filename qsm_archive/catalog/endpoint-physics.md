# Endpoint flow, operators and upstream physics

Endpoint training with counterfactual labels, contrast and stability variants, operator-aware continuation and whole-volume physics controls. The raw-echo, data and teacher branches below cover separate training variables.

Experiments: FLOW-V2, FLOW-V3, FLOW-V4STAB, FLOW-V5, LEGACY-UPSTREAM, LEGACY-SELF

## Algorithm and configuration

- [research/flow_v2_20261105/v2_model.py](../src/research/flow_v2_20261105/v2_model.py)
- [research/flow_v2_20261105/v2_physics.py](../src/research/flow_v2_20261105/v2_physics.py)
- [research/flow_v2_20261105/v2_loss.py](../src/research/flow_v2_20261105/v2_loss.py)
- [research/flow_v2_20261105/v2_data.py](../src/research/flow_v2_20261105/v2_data.py)
- [research/flow_v2_20261105/counterfactual_data.py](../src/research/flow_v2_20261105/counterfactual_data.py)
- [research/flow_v2_20261105/train_v2.py](../src/research/flow_v2_20261105/train_v2.py)
- [research/flow_v2_20261105/train_counterfactual.py](../src/research/flow_v2_20261105/train_counterfactual.py)
- [research/flow_v3_contrast_20261106/contrast_objective.py](../src/research/flow_v3_contrast_20261106/contrast_objective.py)
- [research/flow_v3_contrast_20261106/train_contrast.py](../src/research/flow_v3_contrast_20261106/train_contrast.py)
- [research/flow_v4_stability_20261106/contrast_objective.py](../src/research/flow_v4_stability_20261106/contrast_objective.py)
- [research/flow_v4_stability_20261106/train_stability.py](../src/research/flow_v4_stability_20261106/train_stability.py)
- [research/flow_v5_operator_20261107/operator_model.py](../src/research/flow_v5_operator_20261107/operator_model.py)
- [research/flow_v5_operator_20261107/operator_layer.py](../src/research/flow_v5_operator_20261107/operator_layer.py)
- [research/flow_v5_operator_r1_20261107/operator_model.py](../src/research/flow_v5_operator_r1_20261107/operator_model.py)
- [research/flow_v5_operator_r1_20261107/operator_layer.py](../src/research/flow_v5_operator_r1_20261107/operator_layer.py)
- [research/flow_v5_operator_r1_20261107/train_operator.py](../src/research/flow_v5_operator_r1_20261107/train_operator.py)
- [research/upstream_physics_20261105/projected_physics.py](../src/research/upstream_physics_20261105/projected_physics.py)
- [research/upstream_physics_20261105/whole_volume_model.py](../src/research/upstream_physics_20261105/whole_volume_model.py)
- [research/upstream_alias_20261105/projected_physics.py](../src/research/upstream_alias_20261105/projected_physics.py)
- [research/upstream_alias_20261105/whole_volume_model.py](../src/research/upstream_alias_20261105/whole_volume_model.py)
- [research/upstream_calibrated_20261105/projected_physics.py](../src/research/upstream_calibrated_20261105/projected_physics.py)
- [research/upstream_calibrated_20261105/whole_volume_model.py](../src/research/upstream_calibrated_20261105/whole_volume_model.py)
- [research/real_selfsupervised_20261104/adaptation_model.py](../src/research/real_selfsupervised_20261104/adaptation_model.py)
- [research/real_selfsupervised_20261104/physics.py](../src/research/real_selfsupervised_20261104/physics.py)
- [research/real_selfsupervised_20261104/physics_v2.py](../src/research/real_selfsupervised_20261104/physics_v2.py)

[Source and checkpoint digests](endpoint-physics.json)
