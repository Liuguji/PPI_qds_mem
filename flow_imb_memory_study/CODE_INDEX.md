# 提取代码索引

从公开入口开始阅读 [pipeline.py](pipeline.py)。下表包含嵌套函数和类方法；同名函数按所在行区分。完整来源和原始行范围见 [SOURCE_MAP.json](SOURCE_MAP.json)。

下列六个核心模块的学习副本位置均已按中文教学注释版更新；原始位置及 SOURCE_MAP.json 中的提取快照记录保持不变。包入口、tools/ 和 tests/ 源码也包含教学注释。

## torch_flow.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `_ex_helper_torch` | [18](torch_flow.py#L18) | [11073](../code/core/diag_routines/spinless_fermion copy.py#L11073) |
| `_no_helper_torch` | [33](torch_flow.py#L33) | [11084](../code/core/diag_routines/spinless_fermion copy.py#L11084) |
| `_extract_diag_torch` | [47](torch_flow.py#L47) | [11094](../code/core/diag_routines/spinless_fermion copy.py#L11094) |
| `_con22_torch` | [60](torch_flow.py#L60) | [11104](../code/core/diag_routines/spinless_fermion copy.py#L11104) |
| `_con42_torch` | [69](torch_flow.py#L69) | [11110](../code/core/diag_routines/spinless_fermion copy.py#L11110) |
| `_con24_torch` | [85](torch_flow.py#L85) | [11122](../code/core/diag_routines/spinless_fermion copy.py#L11122) |
| `_build_eta_torch` | [93](torch_flow.py#L93) | [9009](../code/core/diag_routines/spinless_fermion copy.py#L9009) |

## operators.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `_time_evolve_memory_batch_real` | [19](operators.py#L19) | [11446](../code/core/diag_routines/spinless_fermion copy.py#L11446) |
| `_memory_batch_cdw_contribution` | [85](operators.py#L85) | [11497](../code/core/diag_routines/spinless_fermion copy.py#L11497) |
| `_init_flow_imb_memory_gpu_state` | [115](operators.py#L115) | [11519](../code/core/diag_routines/spinless_fermion copy.py#L11519) |
| `_make_flow_gpu_batch` | [170](operators.py#L170) | [11568](../code/core/diag_routines/spinless_fermion copy.py#L11568) |

## pipeline.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `_FlowOperatorNonFiniteError` | [34](pipeline.py#L34) | [44](../code/core/diag_routines/spinless_fermion copy.py#L44) |
| `flow_imb_memory_pipeline` | [40](pipeline.py#L40) | [11581](../code/core/diag_routines/spinless_fermion copy.py#L11581) |
| `↳ _operator_rhs` | [470](pipeline.py#L470) | [12004](../code/core/diag_routines/spinless_fermion copy.py#L12004) |
| `↳ _h_rhs` | [486](pipeline.py#L486) | [12017](../code/core/diag_routines/spinless_fermion copy.py#L12017) |
| `↳ _forward_rhs_factory` | [495](pipeline.py#L495) | [12024](../code/core/diag_routines/spinless_fermion copy.py#L12024) |
| `↳ rhs` | [497](pipeline.py#L497) | [12026](../code/core/diag_routines/spinless_fermion copy.py#L12026) |
| `↳ _backward_rhs_factory` | [507](pipeline.py#L507) | [12034](../code/core/diag_routines/spinless_fermion copy.py#L12034) |
| `↳ rhs` | [509](pipeline.py#L509) | [12036](../code/core/diag_routines/spinless_fermion copy.py#L12036) |
| `↳ _recompute_rhs` | [526](pipeline.py#L526) | [12051](../code/core/diag_routines/spinless_fermion copy.py#L12051) |
| `↳ _hamiltonian_norm` | [533](pipeline.py#L533) | [12058](../code/core/diag_routines/spinless_fermion copy.py#L12058) |
| `↳ _solve` | [543](pipeline.py#L543) | [12066](../code/core/diag_routines/spinless_fermion copy.py#L12066) |
| `↳ _offdiag` | [570](pipeline.py#L570) | [12091](../code/core/diag_routines/spinless_fermion copy.py#L12091) |
| `↳ _solve_forward` | [651](pipeline.py#L651) | [12165](../code/core/diag_routines/spinless_fermion copy.py#L12165) |
| `↳ _evolve_physical_batch` | [715](pipeline.py#L715) | [12225](../code/core/diag_routines/spinless_fermion copy.py#L12225) |
| `↳ _telemetry_record` | [763](pipeline.py#L763) | [12270](../code/core/diag_routines/spinless_fermion copy.py#L12270) |
| `↳ _acquire_segment_slot` | [863](pipeline.py#L863) | [12366](../code/core/diag_routines/spinless_fermion copy.py#L12366) |
| `↳ _release_segment_slot` | [876](pipeline.py#L876) | [12379](../code/core/diag_routines/spinless_fermion copy.py#L12379) |
| `↳ _set_active_slots` | [883](pipeline.py#L883) | [12386](../code/core/diag_routines/spinless_fermion copy.py#L12386) |
| `↳ _maybe_adjust_slots` | [903](pipeline.py#L903) | [12406](../code/core/diag_routines/spinless_fermion copy.py#L12406) |
| `↳ _copy_device_tensor` | [971](pipeline.py#L971) | [12472](../code/core/diag_routines/spinless_fermion copy.py#L12472) |
| `↳ _stage` | [1002](pipeline.py#L1002) | [12503](../code/core/diag_routines/spinless_fermion copy.py#L12503) |
| `↳ _publish` | [1046](pipeline.py#L1046) | [12545](../code/core/diag_routines/spinless_fermion copy.py#L12545) |
| `↳ _prefetch_worker` | [1057](pipeline.py#L1057) | [12556](../code/core/diag_routines/spinless_fermion copy.py#L12556) |
| `↳ _take_prefetched` | [1082](pipeline.py#L1082) | [12580](../code/core/diag_routines/spinless_fermion copy.py#L12580) |
| `↳ _producer` | [1098](pipeline.py#L1098) | [12593](../code/core/diag_routines/spinless_fermion copy.py#L12593) |
| `↳ _transfer_worker` | [1236](pipeline.py#L1236) | [12726](../code/core/diag_routines/spinless_fermion copy.py#L12726) |
| `↳ _consume_operator_segment` | [1300](pipeline.py#L1300) | [12788](../code/core/diag_routines/spinless_fermion copy.py#L12788) |
| `↳ check_endpoint` | [1328](pipeline.py#L1328) | [12813](../code/core/diag_routines/spinless_fermion copy.py#L12813) |
| `↳ _operator_worker` | [1402](pipeline.py#L1402) | [12885](../code/core/diag_routines/spinless_fermion copy.py#L12885) |
| `↳ _completion_worker` | [1427](pipeline.py#L1427) | [12908](../code/core/diag_routines/spinless_fermion copy.py#L12908) |
| `↳ _rebalance_operator_batches` | [1477](pipeline.py#L1477) | [12956](../code/core/diag_routines/spinless_fermion copy.py#L12956) |
| `↳ _finish_segment` | [1616](pipeline.py#L1616) | [13092](../code/core/diag_routines/spinless_fermion copy.py#L13092) |
| `↳ _event_seconds` | [1900](pipeline.py#L1900) | [13367](../code/core/diag_routines/spinless_fermion copy.py#L13367) |
| `↳ _metric_summary` | [1904](pipeline.py#L1904) | [13371](../code/core/diag_routines/spinless_fermion copy.py#L13371) |
| `flow_imb_memory_pipeline` | [2173](pipeline.py#L2173) | [13639](../code/core/diag_routines/spinless_fermion copy.py#L13639) |

## checkpoint_compression.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `tensor_bytes` | [26](checkpoint_compression.py#L26) | [17](../code/core/checkpoint_compression.py#L17) |
| `CompressionOptions` | [32](checkpoint_compression.py#L32) | [22](../code/core/checkpoint_compression.py#L22) |
| `↳ __post_init__` | [49](checkpoint_compression.py#L49) | [33](../code/core/checkpoint_compression.py#L33) |
| `Checkpoint` | [67](checkpoint_compression.py#L67) | [49](../code/core/checkpoint_compression.py#L49) |
| `↳ nbytes` | [85](checkpoint_compression.py#L85) | [64](../code/core/checkpoint_compression.py#L64) |
| `↳ with_tensors` | [89](checkpoint_compression.py#L89) | [67](../code/core/checkpoint_compression.py#L67) |
| `_restore_h4_structure` | [95](checkpoint_compression.py#L95) | [71](../code/core/checkpoint_compression.py#L71) |
| `decode_checkpoint` | [106](checkpoint_compression.py#L106) | [82](../code/core/checkpoint_compression.py#L82) |
| `_error_metrics` | [128](checkpoint_compression.py#L128) | [99](../code/core/checkpoint_compression.py#L99) |
| `_randomized_svd` | [141](checkpoint_compression.py#L141) | [111](../code/core/checkpoint_compression.py#L111) |
| `_select_smallest` | [162](checkpoint_compression.py#L162) | [128](../code/core/checkpoint_compression.py#L128) |
| `encode_checkpoint` | [182](checkpoint_compression.py#L182) | [147](../code/core/checkpoint_compression.py#L147) |
| `↳ accept` | [229](checkpoint_compression.py#L229) | [189](../code/core/checkpoint_compression.py#L189) |
| `_BackgroundCheckpointPipeline` | [295](checkpoint_compression.py#L295) | [246](../code/core/checkpoint_compression.py#L246) |
| `↳ __init__` | [305](checkpoint_compression.py#L305) | [255](../code/core/checkpoint_compression.py#L255) |
| `↳ _check` | [334](checkpoint_compression.py#L334) | [282](../code/core/checkpoint_compression.py#L282) |
| `↳ _fail` | [341](checkpoint_compression.py#L341) | [288](../code/core/checkpoint_compression.py#L288) |
| `↳ add` | [351](checkpoint_compression.py#L351) | [297](../code/core/checkpoint_compression.py#L297) |
| `↳ _reserve_transfer` | [397](checkpoint_compression.py#L397) | [340](../code/core/checkpoint_compression.py#L340) |
| `↳ _encode_and_submit` | [421](checkpoint_compression.py#L421) | [363](../code/core/checkpoint_compression.py#L363) |
| `↳ _encode_loop` | [467](checkpoint_compression.py#L467) | [405](../code/core/checkpoint_compression.py#L405) |
| `↳ _store_pageable` | [492](checkpoint_compression.py#L492) | [429](../code/core/checkpoint_compression.py#L429) |
| `↳ _complete` | [501](checkpoint_compression.py#L501) | [436](../code/core/checkpoint_compression.py#L436) |
| `↳ _completion_loop` | [518](checkpoint_compression.py#L518) | [452](../code/core/checkpoint_compression.py#L452) |
| `↳ finish` | [540](checkpoint_compression.py#L540) | [473](../code/core/checkpoint_compression.py#L473) |
| `↳ close` | [553](checkpoint_compression.py#L553) | [484](../code/core/checkpoint_compression.py#L484) |
| `↳ telemetry` | [571](checkpoint_compression.py#L571) | [501](../code/core/checkpoint_compression.py#L501) |
| `CheckpointWriter` | [581](checkpoint_compression.py#L581) | [509](../code/core/checkpoint_compression.py#L509) |
| `↳ __init__` | [594](checkpoint_compression.py#L594) | [521](../code/core/checkpoint_compression.py#L521) |
| `↳ __enter__` | [630](checkpoint_compression.py#L630) | [554](../code/core/checkpoint_compression.py#L554) |
| `↳ __exit__` | [634](checkpoint_compression.py#L634) | [557](../code/core/checkpoint_compression.py#L557) |
| `↳ _encode` | [638](checkpoint_compression.py#L638) | [560](../code/core/checkpoint_compression.py#L560) |
| `↳ _submit_gpu_candidates` | [645](checkpoint_compression.py#L645) | [566](../code/core/checkpoint_compression.py#L566) |
| `↳ encode` | [664](checkpoint_compression.py#L664) | [584](../code/core/checkpoint_compression.py#L584) |
| `↳ _finish_gpu_candidates` | [681](checkpoint_compression.py#L681) | [600](../code/core/checkpoint_compression.py#L600) |
| `↳ add_initial` | [690](checkpoint_compression.py#L690) | [606](../code/core/checkpoint_compression.py#L606) |
| `↳ _calibrate_lowrank` | [698](checkpoint_compression.py#L698) | [612](../code/core/checkpoint_compression.py#L612) |
| `↳ _finish_future` | [724](checkpoint_compression.py#L724) | [636](../code/core/checkpoint_compression.py#L636) |
| `↳ _submit_cpu` | [731](checkpoint_compression.py#L731) | [642](../code/core/checkpoint_compression.py#L642) |
| `↳ _finish_transfer` | [742](checkpoint_compression.py#L742) | [652](../code/core/checkpoint_compression.py#L652) |
| `↳ add` | [757](checkpoint_compression.py#L757) | [666](../code/core/checkpoint_compression.py#L666) |
| `↳ _queue_transfer` | [807](checkpoint_compression.py#L807) | [714](../code/core/checkpoint_compression.py#L714) |
| `↳ finish` | [839](checkpoint_compression.py#L839) | [744](../code/core/checkpoint_compression.py#L744) |
| `↳ telemetry` | [852](checkpoint_compression.py#L852) | [756](../code/core/checkpoint_compression.py#L756) |
| `↳ close` | [858](checkpoint_compression.py#L858) | [761](../code/core/checkpoint_compression.py#L761) |

## memory_pipeline_devices.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `build_gpu_hamiltonian` | [14](memory_pipeline_devices.py#L14) | [10](../code/core/memory_pipeline_devices.py#L10) |
| `detect_gpu_link_topology` | [98](memory_pipeline_devices.py#L98) | [80](../code/core/memory_pipeline_devices.py#L80) |

## memory_pipeline_scheduling.py

| 声明 | 学习副本位置 | 原始位置 |
|---|---|---|
| `_OperatorCost` | [18](memory_pipeline_scheduling.py#L18) | [12](../code/core/memory_pipeline_scheduling.py#L12) |
| `↳ __init__` | [26](memory_pipeline_scheduling.py#L26) | [20](../code/core/memory_pipeline_scheduling.py#L20) |
| `↳ predict` | [33](memory_pipeline_scheduling.py#L33) | [26](../code/core/memory_pipeline_scheduling.py#L26) |
| `↳ update` | [37](memory_pipeline_scheduling.py#L37) | [29](../code/core/memory_pipeline_scheduling.py#L29) |
| `↳ _fit` | [69](memory_pipeline_scheduling.py#L69) | [55](../code/core/memory_pipeline_scheduling.py#L55) |
| `ReverseLoadBalancer` | [112](memory_pipeline_scheduling.py#L112) | [89](../code/core/memory_pipeline_scheduling.py#L89) |
| `↳ __init__` | [116](memory_pipeline_scheduling.py#L116) | [93](../code/core/memory_pipeline_scheduling.py#L93) |
| `↳ observe` | [131](memory_pipeline_scheduling.py#L131) | [105](../code/core/memory_pipeline_scheduling.py#L105) |
| `↳ _partition` | [157](memory_pipeline_scheduling.py#L157) | [126](../code/core/memory_pipeline_scheduling.py#L126) |
| `↳ decide` | [189](memory_pipeline_scheduling.py#L189) | [152](../code/core/memory_pipeline_scheduling.py#L152) |
| `↳ cycle` | [233](memory_pipeline_scheduling.py#L233) | [191](../code/core/memory_pipeline_scheduling.py#L191) |
| `↳ migrated` | [307](memory_pipeline_scheduling.py#L307) | [254](../code/core/memory_pipeline_scheduling.py#L254) |

