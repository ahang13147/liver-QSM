# Conditional flow matching: original series

Historical package generations CondFlowQSM, v2, v3, v4 and v5. The v4 real-data handoff specifies config/model_cond_v3.json with best_model_30k.pt and sliding-window stride 48. The historical model package version and the endpoint-flow experiment IDs are separate. The shared upstream backbone, scheduler and utilities are identified by content hash; supply the matching licensed code separately.

Experiments: LEGACY-COND, LEGACY-V4-STR48

## Algorithm and configuration

- [CondFlowQSM/dataset_cond.py](../src/CondFlowQSM/dataset_cond.py)
- [CondFlowQSM/train_cond.py](../src/CondFlowQSM/train_cond.py)
- [CondFlowQSM/inference_cond.py](../src/CondFlowQSM/inference_cond.py)
- [CondFlowQSM/config/flow_scheduler.json](../src/CondFlowQSM/config/flow_scheduler.json)
- [CondFlowQSM/config/model_cond.json](../src/CondFlowQSM/config/model_cond.json)
- [CondFlowQSM_v2/dataset_cond.py](../src/CondFlowQSM_v2/dataset_cond.py)
- [CondFlowQSM_v2/train_cond.py](../src/CondFlowQSM_v2/train_cond.py)
- [CondFlowQSM_v2/inference_cond.py](../src/CondFlowQSM_v2/inference_cond.py)
- [CondFlowQSM_v2/config/flow_scheduler.json](../src/CondFlowQSM_v2/config/flow_scheduler.json)
- [CondFlowQSM_v2/config/model_cond.json](../src/CondFlowQSM_v2/config/model_cond.json)
- [CondFlowQSM_v2/config/model_cond_v2.json](../src/CondFlowQSM_v2/config/model_cond_v2.json)
- [CondFlowQSM_v3/dataset_cond.py](../src/CondFlowQSM_v3/dataset_cond.py)
- [CondFlowQSM_v3/train_cond.py](../src/CondFlowQSM_v3/train_cond.py)
- [CondFlowQSM_v3/inference_cond.py](../src/CondFlowQSM_v3/inference_cond.py)
- [CondFlowQSM_v3/config/flow_scheduler.json](../src/CondFlowQSM_v3/config/flow_scheduler.json)
- [CondFlowQSM_v3/config/model_cond.json](../src/CondFlowQSM_v3/config/model_cond.json)
- [CondFlowQSM_v3/config/model_cond_v2.json](../src/CondFlowQSM_v3/config/model_cond_v2.json)
- [CondFlowQSM_v3/config/model_cond_v3.json](../src/CondFlowQSM_v3/config/model_cond_v3.json)
- [CondFlowQSM_v4/dataset_cond.py](../src/CondFlowQSM_v4/dataset_cond.py)
- [CondFlowQSM_v4/train_cond.py](../src/CondFlowQSM_v4/train_cond.py)
- [CondFlowQSM_v4/inference_cond.py](../src/CondFlowQSM_v4/inference_cond.py)
- [CondFlowQSM_v4/config/flow_scheduler.json](../src/CondFlowQSM_v4/config/flow_scheduler.json)
- [CondFlowQSM_v4/config/model_cond.json](../src/CondFlowQSM_v4/config/model_cond.json)
- [CondFlowQSM_v4/config/model_cond_v2.json](../src/CondFlowQSM_v4/config/model_cond_v2.json)
- [CondFlowQSM_v4/config/model_cond_v3.json](../src/CondFlowQSM_v4/config/model_cond_v3.json)
- [CondFlowQSM_v5/dataset_cond.py](../src/CondFlowQSM_v5/dataset_cond.py)
- [CondFlowQSM_v5/train_cond.py](../src/CondFlowQSM_v5/train_cond.py)
- [CondFlowQSM_v5/inference_cond.py](../src/CondFlowQSM_v5/inference_cond.py)
- [CondFlowQSM_v5/config/flow_scheduler.json](../src/CondFlowQSM_v5/config/flow_scheduler.json)
- [CondFlowQSM_v5/config/model_cond.json](../src/CondFlowQSM_v5/config/model_cond.json)
- [CondFlowQSM_v5/config/model_cond_v2.json](../src/CondFlowQSM_v5/config/model_cond_v2.json)
- [CondFlowQSM_v5/config/model_cond_v3.json](../src/CondFlowQSM_v5/config/model_cond_v3.json)
- [CondFlowQSM_v5/modules/drift.py](../src/CondFlowQSM_v5/modules/drift.py)
- [CondFlowQSM_v5/train_drift.py](../src/CondFlowQSM_v5/train_drift.py)
- [CondFlowQSM_v5/inference_drift.py](../src/CondFlowQSM_v5/inference_drift.py)
- [research/condflow_redesign_20261104/global_model.py](../src/research/condflow_redesign_20261104/global_model.py)

## Aggregate results

- [research/v4_original_stride48_20261112/fixed62_comparison.csv](../aggregates/research/v4_original_stride48_20261112/fixed62_comparison.csv)

[Source and checkpoint digests](condflow.json)
