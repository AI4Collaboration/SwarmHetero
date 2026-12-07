# Phase 1 Mechanism Deep-Dive Report (45 Conditions x 10 AlgoTune Tasks)

- **Completed Runs**: 450 | **Conditions**: 45 | **Tasks**: 10
- **Matched Budget**: Strictly 12 LLM calls per task across ALL mechanisms (including discussion/debate turns)
- **Total Cumulative Spend (all 45 conditions)**: $97.77

## 1. Weights x Collaboration Mechanism Matrix (Exact Roster-Balanced, H0_base)

| Topology | Code/Talk | Weight Rung | Mean Test HM | Mean Test GM | Mean OOD HM | Mean OOD GM | K*_valid | Avg USD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `isolated` | 12 / 0 | W0 (1-fam avg) | **11.77x** | 56.29x | 9.13x | 39.27x | 2.26 | $2.66 |
| `isolated` | 12 / 0 | W1 (2-fam avg) | **8.00x** | 55.84x | 6.87x | 54.86x | 2.20 | $2.55 |
| `isolated` | 12 / 0 | W2 (3-fam DKG) | **7.98x** | 69.88x | 4.32x | 36.39x | 2.66 | $2.60 |
| `island_crossover` | 12 / 0 | W0 (1-fam avg) | **4.56x** | 28.32x | 7.12x | 32.96x | 1.95 | $2.64 |
| `island_crossover` | 12 / 0 | W1 (2-fam avg) | **11.53x** | 54.69x | 8.90x | 41.49x | 2.20 | $2.43 |
| `island_crossover` | 12 / 0 | W2 (3-fam DKG) | **6.81x** | 45.96x | 4.25x | 30.90x | 2.70 | $2.46 |
| `shared_pool` | 12 / 0 | W0 (1-fam avg) | **4.66x** | 31.39x | 4.12x | 27.86x | 2.03 | $2.77 |
| `shared_pool` | 12 / 0 | W1 (2-fam avg) | **6.14x** | 38.96x | 5.05x | 35.56x | 2.06 | $2.76 |
| `shared_pool` | 12 / 0 | W2 (3-fam DKG) | **4.90x** | 39.50x | 4.35x | 38.32x | 2.22 | $2.77 |
| `discuss_critique` | 9 / 3 | W1 (2-fam avg) | **5.14x** | 30.75x | 8.50x | 42.53x | 1.89 | $2.27 |
| `discuss_critique` | 9 / 3 | W2 (3-fam DKG) | **4.13x** | 20.27x | 3.72x | 25.73x | 2.05 | $2.33 |
| `debate_2round` | 6 / 6 | W2 (3-fam DKG) | **3.53x** | 18.40x | 3.76x | 19.39x | 1.90 | $1.55 |

## 2. Full 6-Mechanism Spectrum on 3-Family Swarms (DKG) & Pipeline Alignment Ablation

| Condition | Roster | Harness | Topology | Code/Talk | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | USD |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `W2_DKG_H0_isolated` | deepseek+kimi+glm | H0_base | isolated | 12/0 | **7.98x** | 69.88x | 4.32x | 36.39x | 90% | 2.66 | $2.60 |
| `W2_DKG_H0_island` | deepseek+kimi+glm | H0_base | island_crossover | 12/0 | **6.81x** | 45.96x | 4.25x | 30.90x | 90% | 2.70 | $2.46 |
| `W2_DKG_H0_shared` | deepseek+kimi+glm | H0_base | shared_pool | 12/0 | **4.90x** | 39.50x | 4.35x | 38.32x | 80% | 2.22 | $2.77 |
| `W2_DKG_H0_discuss` | deepseek+kimi+glm | H0_base | discuss_critique | 9/3 | **4.13x** | 20.27x | 3.72x | 25.73x | 80% | 2.05 | $2.33 |
| `W2_DKG_H0_debate2` | deepseek+kimi+glm | H0_base | debate_2round | 6/6 | **3.53x** | 18.40x | 3.76x | 19.39x | 70% | 1.90 | $1.55 |
| `W2_DKG_H3_isolated` | deepseek+kimi+glm | H3_harness | isolated | 12/0 | **8.24x** | 87.41x | 7.67x | 79.42x | 90% | 2.80 | $2.37 |
| `W2_DKG_H3_island` | deepseek+kimi+glm | H3_harness | island_crossover | 12/0 | **6.45x** | 21.00x | 3.79x | 18.19x | 90% | 2.42 | $2.57 |
| `W2_DKG_H3_shared` | deepseek+kimi+glm | H3_harness | shared_pool | 12/0 | **13.57x** | 63.58x | 11.75x | 62.40x | 100% | 2.22 | $2.50 |
| `W2_DKG_H3_discuss` | deepseek+kimi+glm | H3_harness | discuss_critique | 9/3 | **11.49x** | 56.50x | 9.87x | 65.49x | 100% | 2.31 | $1.90 |
| `W2_DKG_H3_debate2` | deepseek+kimi+glm | H3_harness | debate_2round | 6/6 | **12.17x** | 39.91x | 10.65x | 40.11x | 100% | 1.84 | $1.30 |
| `W2_DKG_H3_pipeline_aligned` | deepseek+kimi+glm | H3_harness | role_pipeline | 12/0 | **7.84x** | 51.14x | 4.33x | 33.13x | 90% | 2.01 | $2.89 |
| `W2_DKG_H3_pipeline_swapped` | kimi+glm+deepseek | H3_harness | role_pipeline | 12/0 | **4.66x** | 30.81x | 4.09x | 40.23x | 80% | 1.96 | $3.04 |
| `W0_G_H3_pipeline` | glm+glm+glm | H3_harness | role_pipeline | 12/0 | **8.08x** | 22.08x | 7.56x | 23.72x | 100% | 1.39 | $0.88 |
| `W0_D_H3_pipeline` | deepseek+deepseek+deepseek | H3_harness | role_pipeline | 12/0 | **6.24x** | 79.90x | 4.43x | 62.10x | 80% | 1.89 | $0.59 |
| `W0_G_H3_shared` | glm+glm+glm | H3_harness | shared_pool | 12/0 | **9.30x** | 53.95x | 7.83x | 54.53x | 90% | 1.94 | $1.13 |
| `W0_D_H3_shared` | deepseek+deepseek+deepseek | H3_harness | shared_pool | 12/0 | **10.02x** | 92.96x | 4.62x | 57.95x | 90% | 2.51 | $0.67 |
| `W0_G_H3_discuss` | glm+glm+glm | H3_harness | discuss_critique | 9/3 | **5.17x** | 16.91x | 4.55x | 18.15x | 80% | 1.82 | $0.82 |
| `W0_D_H3_discuss` | deepseek+deepseek+deepseek | H3_harness | discuss_critique | 9/3 | **4.25x** | 32.16x | 4.12x | 35.90x | 80% | 2.02 | $0.51 |

## 3. Functional Skills (H2) Cross-Backbone Replication (DeepSeek / Kimi / GLM)

| Condition | Test HM | Test GM | OOD HM | OOD GM | >=2x | K*_v | USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W0_D_H0_island` | **3.43x** | 36.75x | 3.22x | 26.33x | 70% | 1.99 | $0.56 |
| `W0_D_H2_skills_island` | **11.37x** | 62.18x | 4.25x | 31.15x | 90% | 2.39 | $0.61 |
| `W0_D_H3_harness_island` | **8.49x** | 146.25x | 7.59x | 147.60x | 90% | 2.32 | $0.60 |
| `W0_K_H0_island` | **5.58x** | 33.81x | 14.14x | 57.46x | 90% | 1.80 | $6.37 |
| `W0_K_H2_skills_island` | **16.67x** | 97.49x | 8.60x | 92.50x | 100% | 2.00 | $6.46 |
| `W0_G_H0_island` | **4.68x** | 14.41x | 4.01x | 15.10x | 90% | 2.07 | $0.98 |
| `W0_G_H1_persona_island` | **5.43x** | 19.36x | 5.32x | 23.86x | 90% | 2.28 | $0.89 |
| `W0_G_H2_skills_island` | **12.17x** | 46.26x | 11.52x | 50.66x | 100% | 2.32 | $1.06 |
| `W0_G_H3_harness_island` | **3.13x** | 13.16x | 4.10x | 25.55x | 70% | 2.32 | $1.07 |

## 4. Paired Bootstrap & Wilcoxon Comparisons

| Comparison | A | B | Ratio A/B [95% CI] | Wilcoxon p | W/L/T |
|---|---:|---:|---|---:|---|
| `W1_island_vs_W1_isolated_test_hm` | 12.12x | 13.93x | 0.87x [0.47, 1.89] | 1.0000 | 4/6/0 |
| `W1_island_vs_W1_isolated_test_gm` | 54.12x | 47.14x | 1.15x [0.67, 2.05] | 1.0000 | 4/6/0 |
| `W1_shared_vs_W1_isolated_test_hm` | 6.85x | 13.93x | 0.49x [0.42, 0.98] | 0.6953 | 4/5/1 |
| `W1_shared_vs_W1_isolated_test_gm` | 38.81x | 47.14x | 0.82x [0.48, 1.49] | 0.6953 | 4/5/1 |
| `W1_discuss_vs_W1_isolated_test_hm` | 9.33x | 13.93x | 0.67x [0.26, 1.21] | 0.3750 | 4/5/1 |
| `W1_discuss_vs_W1_isolated_test_gm` | 28.33x | 47.14x | 0.60x [0.27, 1.13] | 0.3750 | 4/5/1 |
| `W1_vs_W0_isolated_test_hm` | 13.93x | 10.23x | 1.36x [1.05, 1.57] | 0.2754 | 6/3/1 |
| `W1_vs_W0_isolated_test_gm` | 47.14x | 41.13x | 1.15x [0.65, 1.77] | 0.2754 | 6/3/1 |
| `W2_vs_W0_isolated_test_hm` | 7.98x | 10.23x | 0.78x [0.57, 1.26] | 0.2324 | 6/3/1 |
| `W2_vs_W0_isolated_test_gm` | 69.88x | 41.13x | 1.70x [0.93, 3.56] | 0.2324 | 6/3/1 |
| `W1_vs_W0_island_test_hm` | 12.12x | 6.89x | 1.76x [1.02, 3.99] | 0.0137 | 9/1/0 |
| `W1_vs_W0_island_test_gm` | 54.12x | 26.16x | 2.07x [1.31, 3.52] | 0.0137 | 9/1/0 |
| `W2_vs_W0_island_test_hm` | 6.81x | 6.89x | 0.99x [0.60, 3.09] | 0.0840 | 7/3/0 |
| `W2_vs_W0_island_test_gm` | 45.96x | 26.16x | 1.76x [1.07, 3.11] | 0.0840 | 7/3/0 |
| `W1_vs_W0_shared_test_hm` | 6.85x | 5.39x | 1.27x [1.10, 1.58] | 0.3223 | 7/3/0 |
| `W1_vs_W0_shared_test_gm` | 38.81x | 30.98x | 1.25x [0.76, 2.03] | 0.3223 | 7/3/0 |
| `W2_vs_W0_shared_test_hm` | 4.90x | 5.39x | 0.91x [0.75, 1.17] | 0.5703 | 4/5/1 |
| `W2_vs_W0_shared_test_gm` | 39.50x | 30.98x | 1.27x [0.60, 2.69] | 0.5703 | 4/5/1 |
| `W2_H0_shared_vs_isolated_test_hm` | 4.90x | 7.98x | 0.61x [0.49, 0.94] | 0.1602 | 2/8/0 |
| `W2_H0_shared_vs_isolated_test_gm` | 39.50x | 69.88x | 0.57x [0.23, 1.56] | 0.1602 | 2/8/0 |
| `W2_H0_discuss_vs_isolated_test_hm` | 4.13x | 7.98x | 0.52x [0.12, 0.92] | 0.1309 | 2/7/1 |
| `W2_H0_discuss_vs_isolated_test_gm` | 20.27x | 69.88x | 0.29x [0.06, 0.97] | 0.1309 | 2/7/1 |
| `W2_H0_discuss_vs_shared_test_hm` | 4.13x | 4.90x | 0.84x [0.16, 1.58] | 0.8203 | 6/3/1 |
| `W2_H0_discuss_vs_shared_test_gm` | 20.27x | 39.50x | 0.51x [0.10, 1.48] | 0.8203 | 6/3/1 |
| `W2_H0_debate2_vs_discuss_test_hm` | 3.53x | 4.13x | 0.86x [0.26, 2.70] | 0.3008 | 2/6/2 |
| `W2_H0_debate2_vs_discuss_test_gm` | 18.40x | 20.27x | 0.91x [0.27, 3.46] | 0.3008 | 2/6/2 |
| `W2_H0_debate2_vs_shared_test_hm` | 3.53x | 4.90x | 0.72x [0.14, 1.06] | 0.9102 | 4/4/2 |
| `W2_H0_debate2_vs_shared_test_gm` | 18.40x | 39.50x | 0.47x [0.12, 1.19] | 0.9102 | 4/4/2 |
| `W2_H3_shared_vs_isolated_test_hm` | 13.57x | 8.24x | 1.65x [0.11, 5.16] | 0.7695 | 5/5/0 |
| `W2_H3_shared_vs_isolated_test_gm` | 63.58x | 87.41x | 0.73x [0.18, 2.54] | 0.7695 | 5/5/0 |
| `W2_H3_discuss_vs_isolated_test_hm` | 11.49x | 8.24x | 1.40x [0.10, 3.30] | 0.9219 | 5/5/0 |
| `W2_H3_discuss_vs_isolated_test_gm` | 56.50x | 87.41x | 0.65x [0.19, 1.75] | 0.9219 | 5/5/0 |
| `W2_H3_discuss_vs_shared_test_hm` | 11.49x | 13.57x | 0.85x [0.61, 1.08] | 0.8457 | 4/5/1 |
| `W2_H3_discuss_vs_shared_test_gm` | 56.50x | 63.58x | 0.89x [0.34, 2.12] | 0.8457 | 4/5/1 |
| `W2_H3_debate2_vs_discuss_test_hm` | 12.17x | 11.49x | 1.06x [0.59, 1.35] | 0.3750 | 4/6/0 |
| `W2_H3_debate2_vs_discuss_test_gm` | 39.91x | 56.50x | 0.71x [0.36, 1.45] | 0.3750 | 4/6/0 |
| `W2_H3_debate2_vs_shared_test_hm` | 12.17x | 13.57x | 0.90x [0.57, 0.98] | 0.1934 | 2/7/1 |
| `W2_H3_debate2_vs_shared_test_gm` | 39.91x | 63.58x | 0.63x [0.28, 1.36] | 0.1934 | 2/7/1 |
| `PipeAligned_vs_W2_DKG_H3_pipeline_swapped_test_hm` | 7.84x | 4.66x | 1.68x [0.39, 8.09] | 0.9219 | 5/5/0 |
| `PipeAligned_vs_W2_DKG_H3_pipeline_swapped_test_gm` | 51.14x | 30.81x | 1.66x [0.35, 11.25] | 0.9219 | 5/5/0 |
| `PipeAligned_vs_W0_G_H3_pipeline_test_hm` | 7.84x | 8.08x | 0.97x [0.59, 3.17] | 0.1602 | 8/2/0 |
| `PipeAligned_vs_W0_G_H3_pipeline_test_gm` | 51.14x | 22.08x | 2.32x [0.80, 5.65] | 0.1602 | 8/2/0 |
| `PipeAligned_vs_W0_D_H3_pipeline_test_hm` | 7.84x | 6.24x | 1.26x [0.33, 3.67] | 0.4922 | 3/7/0 |
| `PipeAligned_vs_W0_D_H3_pipeline_test_gm` | 51.14x | 79.90x | 0.64x [0.23, 1.50] | 0.4922 | 3/7/0 |
| `PipeAligned_vs_W2_DKG_H3_shared_test_hm` | 7.84x | 13.57x | 0.58x [0.31, 1.07] | 0.8457 | 5/5/0 |
| `PipeAligned_vs_W2_DKG_H3_shared_test_gm` | 51.14x | 63.58x | 0.80x [0.26, 2.20] | 0.8457 | 5/5/0 |
| `PipeAligned_vs_W2_DKG_H3_isolated_test_hm` | 7.84x | 8.24x | 0.95x [0.05, 4.30] | 0.9219 | 5/5/0 |
| `PipeAligned_vs_W2_DKG_H3_isolated_test_gm` | 51.14x | 87.41x | 0.59x [0.15, 1.76] | 0.9219 | 5/5/0 |
| `H2_vs_H0_D_test_hm` | 11.37x | 3.43x | 3.31x [0.98, 20.91] | 0.4316 | 5/3/2 |
| `H2_vs_H0_D_test_gm` | 62.18x | 36.75x | 1.69x [0.46, 7.95] | 0.4316 | 5/3/2 |
| `H2_vs_H0_D_ood_hm` | 4.25x | 3.22x | 1.32x [0.81, 7.00] | 0.9102 | 3/5/2 |
| `H2_vs_H0_K_test_hm` | 16.67x | 5.58x | 2.99x [0.53, 29.69] | 0.4316 | 5/4/1 |
| `H2_vs_H0_K_test_gm` | 97.49x | 33.81x | 2.88x [0.74, 12.44] | 0.4316 | 5/4/1 |
| `H2_vs_H0_K_ood_hm` | 8.60x | 14.14x | 0.61x [0.22, 9.81] | 0.8457 | 5/5/0 |
| `H2_vs_H0_G_test_hm` | 12.17x | 4.68x | 2.60x [1.13, 5.99] | 0.0371 | 7/2/1 |
| `H2_vs_H0_G_test_gm` | 46.26x | 14.41x | 3.21x [1.37, 9.53] | 0.0371 | 7/2/1 |
| `H2_vs_H0_G_ood_hm` | 11.52x | 4.01x | 2.87x [1.23, 8.14] | 0.0371 | 7/2/1 |

## 5. Post-Discussion Breakthrough Highlights (>1.5x jump after critique/debate)

- **W1_DDK_H0_discuss | `max_clique_cpsat`**: R1 `1.0x` -> Post-Discussion `2098.9x` (Sealed Test `2006.5x`, OOD `2465.6x`, winner `kimi`): ## Strategy

The previous round failed purely on Cython typing, not on algorithm. I fix the intrinsic declarations with a proper `cdef extern from *` verbatim-C block (`_ctz64`/`_popcnt64`), and use raw `u64*` buffers (no `vector`, no per-node malloc) with a s
- **W2_DKG_H3_debate2 | `graph_coloring_assign`**: R1 `1.0x` -> Post-Discussion `1168.9x` (Sealed Test `1370.9x`, OOD `807.9x`, winner `deepseek`): ## Strategy

Implement an exact DSATUR branch-and-bound graph coloring solver in C++ (via Cython) with:
- Flat `uint64_t` bitmask adjacency supporting arbitrary `n` (multi-word)
- Greedy DSATUR upper bound + greedy clique lower bound (early exit when LB==UB)
-
- **W2_DKG_H3_discuss | `max_clique_cpsat`**: R1 `1.0x` -> Post-Discussion `926.3x` (Sealed Test `879.1x`, OOD `1433.1x`, winner `kimi`): ## Strategy

The previous round failed at Cython compile time (module-level `best_size` mutated inside a `cdef` function without `global`, plus undeclared `__builtin_ctzll`/`make_pair`). This round I encapsulate everything inside a `cdef class` (no globals), e
- **W1_DDK_H0_discuss | `graph_coloring_assign`**: R1 `0.3x` -> Post-Discussion `838.3x` (Sealed Test `1159.8x`, OOD `533.5x`, winner `kimi`): Strategy: Fuse a compiled bitset-DSATUR branch-and-bound kernel with safe neighborhood-dominance reduction, connected-component decomposition, and a CP-SAT fallback only for residual hard instances. The exact search tries every k from a greedy clique lower bou
- **W2_DKG_H3_discuss | `graph_coloring_assign`**: R1 `1.0x` -> Post-Discussion `175.4x` (Sealed Test `207.1x`, OOD `277.3x`, winner `deepseek`): ## Strategy

The reference spends most of its time in Python-level NetworkX preprocessing and a full CP-SAT model. I replace it with an exact **DSATUR branch-and-bound** kernel written in C (via Cython), which is the standard state-of-the-art exact algorithm f
- **W1_GGD_H0_discuss | `graph_coloring_assign`**: R1 `1.0x` -> Post-Discussion `161.4x` (Sealed Test `202.6x`, OOD `273.1x`, winner `deepseek`): ## Strategy

The reference builds a full CP-SAT model for the whole graph. My approach: (1) split into connected components (chromatic number of disjoint union = max of parts), (2) run a fast numba-compiled **DSATUR** heuristic for an upper bound, (3) compute 
- **W1_KKG_H0_discuss | `graph_coloring_assign`**: R1 `1.8x` -> Post-Discussion `114.0x` (Sealed Test `122.5x`, OOD `125.3x`, winner `kimi`): Strategy: safely reduce dominated vertices, decompose the remaining graph, and solve each component independently. A compiled incremental DSATUR branch-and-bound handles most cores exactly; difficult or aborted searches fall back to a clique-seeded CP-SAT feas
- **W2_DKG_H0_debate2 | `graph_coloring_assign`**: R1 `3.2x` -> Post-Discussion `95.4x` (Sealed Test `131.0x`, OOD `51.8x`, winner `deepseek`): **Strategy**: Decompose the graph into connected components and solve each independently. For each component, compute a DSATUR heuristic upper bound and a greedy clique lower bound; if they match, return immediately. Otherwise, run a bitset-accelerated DSATUR 
- **W2_DKG_H3_debate2 | `minimum_volume_ellipsoid`**: R1 `2.4x` -> Post-Discussion `56.9x` (Sealed Test `62.5x`, OOD `59.2x`, winner `glm`): ## Strategy Note

Port Agent 2's verified dual active-set Newton (on lifted Z=[pts,1]) into a single Numba `@njit` kernel with hand-written Cholesky, triangular solves, and Gaussian elimination (no SciPy dispatch overhead, `fastmath=False` for numerical safety
- **W2_DKG_H3_discuss | `minimum_volume_ellipsoid`**: R1 `9.2x` -> Post-Discussion `176.5x` (Sealed Test `197.4x`, OOD `249.3x`, winner `kimi`): ## Strategy

The Round-3 failure was almost certainly a **reconstruction bug**: the optimal ellipsoid is `X = S^{-1/2}/√d` (not `S^{-1/2}`), where `S` is the Schur complement of the dual matrix `M = Σ wᵢ uᵢuᵢᵀ`, with `uᵢ=(aᵢ,1)`. The factor `1/√d` is exactly w
- **W1_GGD_H0_discuss | `ode_stiff_robertson`**: R1 `30.6x` -> Post-Discussion `443.4x` (Sealed Test `474.3x`, OOD `543.9x`, winner `deepseek`): Strategy: Fuse the mass-conserving 2D reduction (eliminate y3 = M − y1 − y2) with a custom Cython implementation of an adaptive 3-stage Radau IIA (order 5, L-stable) using step-doubling error control. This avoids Python callback overhead entirely while guarant
- **W2_DKG_H0_discuss | `minimum_volume_ellipsoid`**: R1 `13.0x` -> Post-Discussion `185.6x` (Sealed Test `74.0x`, OOD `399.7x`, winner `deepseek`): Looking at this problem, I need to solve the minimum volume covering ellipsoid via its dual formulation (Khachiyan's lifted form). The key insight is that the dual is: maximize log det(Σ uᵢ bᵢbᵢᵀ) over the simplex, where bᵢ=[aᵢ;1]. I'll use Frank-Wolfe with aw
