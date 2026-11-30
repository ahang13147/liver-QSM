# Liver QSM research archive
     
This archive follows the development of abdominal field-to-susceptibility reconstruction, from conditional flow matching and physics-unrolled inversion through tissue/noise separation. The family branches are curated, cumulative snapshots of this release. The scientific parent and control for each experiment are specified in the family descriptions and historical registry. The separate realistic-phantom repair branch retains its own original Git ancestry.

| Research family | Experiment names | Branch | Source/config files | Aggregate tables |
|---|---|---|---:|---:|
| [Conditional flow matching: original series](catalog/condflow.md) | LEGACY-COND, LEGACY-V4-STR48 | [research/condflow](https://github.com/ahang13147/liver-QSM/tree/research/condflow) | 36 | 1 |
| [Endpoint flow, operators and upstream physics](catalog/endpoint-physics.md) | FLOW-V2, FLOW-V3, FLOW-V4STAB, FLOW-V5, LEGACY-UPSTREAM, LEGACY-SELF | [research/endpoint-physics](https://github.com/ahang13147/liver-QSM/tree/research/endpoint-physics) | 25 | 0 |
| [Echo interventions, physics teachers and paired flow](catalog/paired-teachers.md) | FLOW-RAW, FLOW-TIME, FLOW-TEACHER, FLOW-DYNAMIC, FLOW-PAIR | [research/paired-teachers](https://github.com/ahang13147/liver-QSM/tree/research/paired-teachers) | 15 | 0 |
| [Freeform synthetic fields, paired observations and contrast losses](catalog/freeform-data.md) | FLOW-SHAPE, FLOW-CONTRAST | [research/freeform-data](https://github.com/ahang13147/liver-QSM/tree/research/freeform-data) | 18 | 0 |
| [Frozen test sets and original-method comparator provenance](catalog/benchmarks.md) | FM1, QSM-EV2, BASE-XQSM, BASE-TKD | [research/benchmarks](https://github.com/ahang13147/liver-QSM/tree/research/benchmarks) | 9 | 2 |
| [Field/magnitude inversion to frozen N00](catalog/unrolled-n00.md) | FM2, NB3, RI1, RI2, BG1, EC1 | [research/unrolled-n00](https://github.com/ahang13147/liver-QSM/tree/research/unrolled-n00) | 23 | 2 |
| [N increment response and fixed-reference controls](catalog/n-increment.md) | QSM-NF, QSM-AR, QSM-GC | [research/n-increment](https://github.com/ahang13147/liver-QSM/tree/research/n-increment) | 14 | 3 |
| [Frozen N and CondFlow controller routes](catalog/dualrl.md) | QSM-DUALRL | [research/dualrl](https://github.com/ahang13147/liver-QSM/tree/research/dualrl) | 10 | 1 |
| [Reliability maps and new tissue/noise inversion](catalog/tissue-reliability.md) | LR, Frozen N00 reliability, Tissue scratch S01/S02, oracle | [research/tissue-reliability](https://github.com/ahang13147/liver-QSM/tree/research/tissue-reliability) | 13 | 1 |
| [Tissue-probability multiplication](catalog/gab.md) | GAB-ON, GAB-OFF | [research/gab](https://github.com/ahang13147/liver-QSM/tree/research/gab) | 3 | 3 |
| [Physical initialization ablation](catalog/pia.md) | PIA-REG, PIA-MIX | [research/pia](https://github.com/ahang13147/liver-QSM/tree/research/pia) | 3 | 6 |
| [Residual supervision on the MIX route](catalog/rps.md) | RPS-DELTA, RPS-REPEAT | [research/rps](https://github.com/ahang13147/liver-QSM/tree/research/rps) | 4 | 7 |
| [Residual and adaptive null supervision on GAB-ON](catalog/gon.md) | GON-SIGNAL, GON-ADAPTIVE | [research/gon](https://github.com/ahang13147/liver-QSM/tree/research/gon) | 4 | 7 |
| Realistic liver phantoms and training repairs | Phantom simulation, EMA/sampler, masked inference and geometry | [research/phantom-repairs](https://github.com/ahang13147/liver-QSM/tree/research/phantom-repairs) | | |

## Reading the results

- [Historical experiment IDs and their scientific parents](catalog/historical-ids.json) disambiguate short names such as N and C. The later GAB, PIA, RPS and GON protocols are stored within their respective families.
- [Checkpoint identifiers](catalog/checkpoints.json) list digests of the original CondFlow reference and two frozen EC1-N parent seeds, plus verified recent ablation checkpoints. The original handoff uses the v4 package, its v3-named configuration and a stride of 48.
- [Baseline provenance](catalog/baseline-provenance.json) records author-distributed or challenge-release entry points and reconstruction challenge digests. Comparator code and weights must be obtained from their respective distributors.
- The original frozen benchmark contains 62 evaluation items. The separate v2 benchmark contains 568. Keep evaluation version, susceptibility reference, region, noise level, known-increment amplitude and units together. MAE is in ppm. NRMSE and HFEN are ratios where marked; percent-labeled files express those ratios times 100. Source-level aggregation prevents multiple noise or injection variations from supplying extra independent subjects.
- Known-increment scores measure a paired response on a real background; absolute phantom scores measure error against a synthetic susceptibility truth. Zero-injection, changed-noise controls quantify spurious change. Stage summaries separate the physical initialization, learned residual output and final physical consistency.
- Clinical inputs, individual predictions, source identifiers, restricted third-party implementations, weight binaries and workstation/cluster operations stay outside this public source collection. To replicate historical runs use the recorded digests with authorized local inputs, packages and checkpoints. The core source and representative configurations are organized in their recorded paths; historical jobs may additionally require the laboratory's original manifests, private training/evaluation assets, prepared runtime layout or external implementation. Check a family's JSON for the exact files present.
- The controller snapshot entitled metrics_seed_means originates from an interim 14-of-21 review on 2026-11-22. The file covers only arms represented in it. A missing arm is not a zero score.
