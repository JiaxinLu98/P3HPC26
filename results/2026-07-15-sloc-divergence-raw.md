## SLOC per variant (engine only; import closure from entries)

| variant | WGSL kernels | host (TS/C++) | total | files |
|---|---|---|---|---|
| V0 (faithful) | 1920 | 3082 | 5002 | 35 |
| V1 (indirect dispatch) | 2299 | 3706 | 6005 | 47 |
| V2 (batched readback) | 2511 | 3925 | 6436 | 55 |
| native C++ (V0 port) | 1818 | 1138 | 2956 | 20 |
| shared program+driver (cspa/app/perf/projections) | 0 | 603 | 603 | 5 |
| correctness harness (cpu_reference, excluded) | 0 | 90 | 90 | 1 |

## Pairwise code divergence  d = 1 − SLOC(A∩B)/SLOC(A∪B)

| pair | all | WGSL layer | host layer |
|---|---|---|---|
| V0 vs V1 | 0.28 | 0.16 | 0.35 |
| V0 vs V2 | 0.33 | 0.24 | 0.38 |
| V0 vs native | 0.70 | 0.05 | 1.00 |
| V1 vs V2 | 0.22 | 0.08 | 0.29 |
| V1 vs native | 0.75 | 0.21 | 1.00 |
| V2 vs native | 0.76 | 0.28 | 1.00 |

Code divergence (mean pairwise, TS protocol variants V0/V1/V2): **0.28**
WGSL shared by all four implementations: 1818/2511 SLOC (72%), byte-identical files.

## Per-file detail

<details><summary>V0 (35 files, 5002 SLOC)</summary>

- src/ctx.ts — 190
- src/kernels/build_index.wgsl — 46
- src/kernels/copy_project.wgsl — 16
- src/kernels/init_index.wgsl — 15
- src/kernels/join_count.wgsl — 62
- src/kernels/join_count_bs.wgsl — 44
- src/kernels/join_result.wgsl — 76
- src/kernels/join_result_bs.wgsl — 58
- src/kernels/prefix_sum.wgsl — 75
- src/lie.ts — 106
- src/perf.ts — 162
- src/projections.ts — 12
- src/ra.ts — 223
- src/radix_sort/gpu_lex_sort.ts — 98
- src/radix_sort/pack_pairs.ts — 99
- src/radix_sort/pack_pairs.wgsl — 27
- src/radix_sort/radix_sort.wgsl — 338
- src/radix_sort/sort.ts — 417
- src/radix_sort/split.ts — 134
- src/radix_sort/split_pairs.wgsl — 35
- src/relation.ts — 124
- src/scan.ts — 80
- src/set_ops/add_sizes.wgsl — 7
- src/set_ops/balanced_path/common/balanced_path_biased_by_key.wgsl — 220
- src/set_ops/balanced_path/common/by_key/merge_disjoint_by_key.wgsl — 296
- src/set_ops/balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl — 453
- src/set_ops/gpu_merge_disjoint_by_key.ts — 242
- src/set_ops/gpu_set_difference_by_key.ts — 225
- src/set_ops/gpu_set_union_by_key.ts — 225
- src/set_ops/set_ops_args.wgsl — 27
- src/set_ops/utils.ts — 551
- src/setops_packed.ts — 76
- src/update/dedup_delta_ordered.ts — 118
- src/update/dedup_ordered_args.wgsl — 15
- src/update/update_delta_ordered.wgsl — 110
</details>

<details><summary>V1 (47 files, 6005 SLOC)</summary>

- src/ctx.ts — 190
- src/kernels/build_index.wgsl — 46
- src/kernels/build_index_meta.wgsl — 46
- src/kernels/chunk_bounds.wgsl — 47
- src/kernels/copy_project.wgsl — 16
- src/kernels/index_meta.wgsl — 26
- src/kernels/init_index.wgsl — 15
- src/kernels/init_index_meta.wgsl — 16
- src/kernels/join_count.wgsl — 62
- src/kernels/join_count_bs.wgsl — 44
- src/kernels/join_result.wgsl — 76
- src/kernels/join_result_bs.wgsl — 58
- src/kernels/join_result_bs_soa.wgsl — 61
- src/kernels/prefix_sum.wgsl — 75
- src/perf.ts — 162
- src/projections.ts — 12
- src/radix_sort/args_writer.ts — 87
- src/radix_sort/gpu_lex_sort.ts — 98
- src/radix_sort/pack_pairs.ts — 99
- src/radix_sort/pack_pairs.wgsl — 27
- src/radix_sort/radix_sort.wgsl — 338
- src/radix_sort/sort.ts — 417
- src/radix_sort/split.ts — 134
- src/radix_sort/split_pairs.wgsl — 35
- src/radix_sort/write_args_simple.wgsl — 14
- src/radix_sort/write_sort_args.wgsl — 28
- src/relation.ts — 124
- src/scan.ts — 80
- src/set_ops/add_sizes.wgsl — 7
- src/set_ops/balanced_path/common/balanced_path_biased_by_key.wgsl — 220
- src/set_ops/balanced_path/common/by_key/merge_disjoint_by_key.wgsl — 296
- src/set_ops/balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl — 453
- src/set_ops/fused_dedup_setdiff.ts — 141
- src/set_ops/fused_dedup_setdiff.wgsl — 141
- src/set_ops/gpu_merge_disjoint_by_key.ts — 242
- src/set_ops/gpu_set_difference_by_key.ts — 225
- src/set_ops/gpu_set_union_by_key.ts — 225
- src/set_ops/set_ops_args.wgsl — 27
- src/set_ops/utils.ts — 551
- src/update/dedup_delta_ordered.ts — 118
- src/update/dedup_ordered_args.wgsl — 15
- src/update/update_delta_ordered.wgsl — 110
- src/v1/ctx_v1.ts — 89
- src/v1/lie_v1.ts — 158
- src/v1/ra_v1.ts — 384
- src/v1/relation_v1.ts — 77
- src/v1/setops_v1.ts — 93
</details>

<details><summary>V2 (55 files, 6436 SLOC)</summary>

- src/ctx.ts — 190
- src/kernels/append_pairs.wgsl — 19
- src/kernels/build_index.wgsl — 46
- src/kernels/build_index_meta.wgsl — 46
- src/kernels/bump_count.wgsl — 14
- src/kernels/chunk_bounds.wgsl — 47
- src/kernels/copy_project.wgsl — 16
- src/kernels/index_meta.wgsl — 26
- src/kernels/init_index.wgsl — 15
- src/kernels/init_index_meta.wgsl — 16
- src/kernels/join_count.wgsl — 62
- src/kernels/join_count_bs.wgsl — 44
- src/kernels/join_result.wgsl — 76
- src/kernels/join_result_bs.wgsl — 58
- src/kernels/join_result_bs_soa.wgsl — 61
- src/kernels/join_result_cap.wgsl — 81
- src/kernels/join_result_cap_bs.wgsl — 63
- src/kernels/prefix_sum.wgsl — 75
- src/kernels/setop_guard.wgsl — 18
- src/kernels/total_from_scan.wgsl — 17
- src/perf.ts — 162
- src/projections.ts — 12
- src/radix_sort/args_writer.ts — 87
- src/radix_sort/gpu_lex_sort.ts — 98
- src/radix_sort/pack_pairs.ts — 99
- src/radix_sort/pack_pairs.wgsl — 27
- src/radix_sort/radix_sort.wgsl — 338
- src/radix_sort/sort.ts — 417
- src/radix_sort/split.ts — 134
- src/radix_sort/split_pairs.wgsl — 35
- src/radix_sort/write_args_simple.wgsl — 14
- src/radix_sort/write_sort_args.wgsl — 28
- src/relation.ts — 124
- src/scan.ts — 80
- src/set_ops/add_sizes.wgsl — 7
- src/set_ops/balanced_path/common/balanced_path_biased_by_key.wgsl — 220
- src/set_ops/balanced_path/common/by_key/merge_disjoint_by_key.wgsl — 296
- src/set_ops/balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl — 453
- src/set_ops/fused_dedup_setdiff.ts — 141
- src/set_ops/fused_dedup_setdiff.wgsl — 141
- src/set_ops/gpu_merge_disjoint_by_key.ts — 242
- src/set_ops/gpu_set_difference_by_key.ts — 225
- src/set_ops/gpu_set_union_by_key.ts — 225
- src/set_ops/set_ops_args.wgsl — 27
- src/set_ops/utils.ts — 551
- src/update/dedup_delta_ordered.ts — 118
- src/update/dedup_ordered_args.wgsl — 15
- src/update/update_delta_ordered.wgsl — 110
- src/v1/ctx_v1.ts — 89
- src/v1/relation_v1.ts — 77
- src/v1/setops_v1.ts — 93
- src/v2/ctx_v2.ts — 169
- src/v2/lie_v2.ts — 230
- src/v2/ra_v2.ts — 285
- src/v2/setops_v2.ts — 77
</details>

<details><summary>native (20 files, 2956 SLOC)</summary>

- native/engine.hpp — 379
- native/main.cpp — 136
- native/primitives.hpp — 307
- native/wgpu_boot.hpp — 316
- src/kernels/build_index.wgsl — 46
- src/kernels/copy_project.wgsl — 16
- src/kernels/init_index.wgsl — 15
- src/kernels/join_count.wgsl — 62
- src/kernels/join_result.wgsl — 76
- src/kernels/prefix_sum.wgsl — 75
- src/radix_sort/pack_pairs.wgsl — 27
- src/radix_sort/radix_sort.wgsl — 338
- src/radix_sort/split_pairs.wgsl — 35
- src/set_ops/add_sizes.wgsl — 7
- src/set_ops/balanced_path/common/balanced_path_biased_by_key.wgsl — 220
- src/set_ops/balanced_path/common/by_key/merge_disjoint_by_key.wgsl — 296
- src/set_ops/balanced_path/common/by_key/set_availability_decoupled_lookback_by_key.wgsl — 453
- src/set_ops/set_ops_args.wgsl — 27
- src/update/dedup_ordered_args.wgsl — 15
- src/update/update_delta_ordered.wgsl — 110
</details>

<details><summary>shared (5 files, 603 SLOC)</summary>

- src/app.ts — 247
- src/cspa.ts — 148
- src/perf.ts — 162
- src/projections.ts — 12
- src/utils.ts — 34
</details>

