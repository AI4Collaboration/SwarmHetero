# Selecting from independent agents

**DKG ranked higher on 22 of 29 tasks** against the mean of the three single-family rosters (+9.03 dev percentile points). The mean difference turns slightly negative against Kimi alone. Kimi + GLM has the largest gain against its own two-family baseline.

All agents worked independently for four rounds without seeing peer solutions or notes. These comparisons measure selection after generation. They cannot establish that enabling communication helps.

## Roster comparisons

D = DeepSeek, K = Kimi, G = GLM. Each letter represents one agent. Each cell gives the mean difference in **12-agent percentile points** and **(wins/losses/ties)**. Each task gets one vote. The last two columns use exactly the same tasks and winners.

| Comparison | Dev · 29 tasks | Dev · 8 matched | Held-out · 8 matched |
|---|---:|---:|---:|
| Pooled | +9.03 (22/7/0) | +9.73 (5/3/0) | +10.41 (5/3/0) |
| DKG vs DDD | +9.06 (19/10/0) | +6.95 (4/4/0) | +16.62 (6/2/0) |
| DKG vs KKK | -0.28 (9/19/1) | +7.21 (3/5/0) | -5.52 (2/5/1) |
| DKG vs GGG | +18.32 (21/8/0) | +15.02 (5/3/0) | +20.13 (7/1/0) |
| KG | +8.75 (21/6/2) | +8.79 (6/2/0) | +9.46 (5/3/0) |
| DK | +5.67 (18/8/3) | +5.14 (4/4/0) | +3.52 (5/3/0) |
| DG | +1.97 (13/11/5) | +3.71 (3/5/0) | +1.87 (3/4/1) |

Pooled compares DKG with the mean of DDD, KKK and GGG. The three `vs` columns in the task tables compare DKG with each roster separately. For each pair we average its two mixed rosters equally and subtract the equal mean of its two homogeneous rosters. For example, DG = (DDG + DGG)/2 − (DDD + GGG)/2.

**Why the KG baseline matters.** Using the same (KKG + KGG)/2 selection rule, the gain depends on which single family it replaces.

| Additional comparison | Dev · all tasks | Dev · matched | Held-out · matched |
|---|---:|---:|---:|
| KG vs KKK | -0.56 (8/19/2) | +4.88 (3/5/0) | -3.36 (3/5/0) |
| KG vs GGG | +18.05 (19/9/1) | +12.70 (5/3/0) | +22.29 (7/1/0) |

To measure communication, compare communicating KKG and KGG with their respective isolated controls at the same budget. KKK is a separate check on whether mixing improves on Kimi alone.

## Held-out coverage

Only a complete set of 12 individual outcomes supports a held-out percentile. On each remaining task, 55 of 220 trios contain the overall winner and can inherit its raw score. We exclude these partial tasks from the paired comparison. The agent column counts distinct agent slots with a score for their best dev submission. The same submission can win many trios.

| Archive | Complete tasks | Agent scores | Trios with raw score | Trios with rank |
|---|---:|---:|---:|---:|
| AlphaEvolve | 4/5 | 49/60 | 935/1100 | 880/1100 |
| ALE-Bench | 0/8 | 8/96 | 440/1760 | 0/1760 |
| ADRS | 4/4 | 48/48 | 880/880 | 880/880 |
| AlgoTune | 0/12 | 12/144 | 660/2640 | 0/2640 |
| Total | 8/29 | 117/348 | 2915/6380 | 1760/6380 |

Each I12 run stores one outcome for its best dev submission. The [per-agent cache](https://github.com/AI4Collaboration/SwarmHetero/blob/42fe38d9cadd5a105249b4ef82f31c5a97211955a8d8e697ea2e963ef48b47e5/results/v3_analysis/per_agent_ood_eval.json) covers 96 of 348 agent slots across four AlphaEvolve tasks and all four ADRS tasks. `ae_second_autocorr` has only its champion. ALE-Bench has private Elo for the champion. Its cached individual scores come from separate 3×16 runs. AlgoTune has only champion [fresh_v2 OOD speedups](https://github.com/AI4Collaboration/SwarmHetero/blob/e7c41628a36786d92bcc5c0b916349db09585123c22536978311de696ad49a21/results/v3_analysis/algotune_fresh_v2_audit.json). A different roster or run cannot fill a missing score.

We check the task, condition, agent, model, dev validity, score and round where recorded. ADRS omits round IDs. For 3 agents on `adrs_cloudcast` and `adrs_txn_scheduling`, different programs tied on dev. We follow the [cache builder](https://github.com/AI4Collaboration/SwarmHetero/blob/42fe38d9cadd5a105249b4ef82f31c5a97211955a8d8e697ea2e963ef48b47e5/scripts/offline_decomposition.py#L824-L853) and use the first best round. Excluding both tasks gives the following sensitivity check.

| Held-out · 6 tasks | Pooled | vs DDD | vs KKK | vs GGG | KG | DK | DG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean (W/L/T) | +13.51 (4/2/0) | +19.29 (5/1/0) | -3.28 (2/4/0) | +24.50 (6/0/0) | +13.31 (4/2/0) | +4.54 (4/2/0) | +0.29 (2/3/1) |

## How we counted a win

For each of the 12 agents (four per family) we keep the best valid dev submission. We enumerate all 220 unordered trios, with 4 for each single-family roster, 24 for each 2+1 roster and 64 for DKG. The best dev submission wins, breaking ties by earlier round then lower agent index. We freeze these choices before looking up their held-out scores. For each split we rank the same 12 submissions by 100 × (number lower + half the number tied, including self) / 12. We average the selected ranks within each roster and compute task differences before rounding.

Invalid histories share the bottom dev rank. 57 trios had no valid submission and retain that dev rank with no held-out outcome. The pooled dev gain was +8.40 on the 14 tasks without transport errors and +9.94 on the 17 tasks outside AlgoTune.

AlphaEvolve and ADRS maximize valid dev score. AlgoTune maximizes valid dev speedup. ALE-Bench prioritizes passing all public cases, then the accepted count and then the direction-adjusted mean score on accepted cases.

## Dev differences by task

The seven columns follow the comparison definitions above. A positive difference counts as one win, a negative difference as one loss and an exact zero as one tie.

| Task | Pooled | vs DDD | vs KKK | vs GGG | KG | DK | DG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ae_circle_packing_rectangle` | +20.14 | +22.92 | -10.42 | +47.92 | +22.22 | +9.72 | +4.86 |
| `ae_circle_packing_square` | -0.69 | -8.33 | -6.25 | +12.50 | +2.60 | -2.26 | -2.60 |
| `ae_heilbronn_convex` | -3.30 | -0.52 | -13.02 | +3.65 | -1.39 | -1.74 | -5.21 |
| `ae_heilbronn_triangle` | +15.97 | +31.25 | -10.42 | +27.08 | +11.81 | +13.89 | -2.43 |
| `ae_second_autocorr` | +14.41 | +15.10 | -11.98 | +40.10 | +18.06 | +6.08 | +1.22 |
| `ahc002` | +15.10 | +15.10 | -11.98 | +42.19 | +19.10 | +6.08 | +2.43 |
| `ahc004` | -2.08 | +2.08 | +0.00 | -8.33 | -1.22 | +0.52 | -6.08 |
| `ahc005` | -2.17 | +1.30 | -13.28 | +5.47 | -1.04 | -2.43 | +0.00 |
| `ahc006` | +14.24 | +1.04 | -11.46 | +53.12 | +22.22 | +0.00 | +9.72 |
| `ahc007` | +5.47 | +26.30 | -15.36 | +5.47 | +1.74 | +9.55 | +0.52 |
| `ahc009` | +15.97 | +31.25 | -10.42 | +27.08 | +11.81 | +13.89 | -2.43 |
| `ahc010` | +29.86 | +50.00 | -10.42 | +50.00 | +23.26 | +23.26 | +0.00 |
| `ahc012` | +0.30 | -10.81 | -8.72 | +20.44 | +2.95 | -2.95 | +2.60 |
| `adrs_cant_be_late` | +15.97 | +33.33 | +25.00 | -10.42 | +10.76 | -2.60 | +14.93 |
| `adrs_cloudcast` | +22.92 | -10.42 | +22.92 | +56.25 | +9.72 | +9.72 | +26.39 |
| `adrs_llm_sql` | -3.95 | +0.91 | -1.17 | -11.59 | -2.43 | -1.22 | -3.82 |
| `adrs_txn_scheduling` | +10.76 | -13.54 | +51.04 | -5.21 | +17.01 | +15.62 | -2.43 |
| `cholesky_factorization` | +5.64 | -7.55 | +34.11 | -9.64 | +4.86 | +11.11 | -1.22 |
| `communicability` | +0.78 | -5.47 | +7.03 | +0.78 | -3.12 | +0.00 | +2.08 |
| `convolve2d_full_fill` | +7.64 | +35.42 | +2.08 | -14.58 | +0.00 | +9.72 | +5.56 |
| `graph_coloring_assign` | +7.90 | -14.32 | +19.01 | +19.01 | +0.00 | +7.99 | +6.94 |
| `lasso` | -1.91 | +3.65 | -17.19 | +7.81 | +0.52 | -1.04 | -3.30 |
| `max_flow_min_cost` | +20.14 | +22.92 | -10.42 | +47.92 | +22.22 | +9.72 | +4.86 |
| `minimum_volume_ellipsoid` | +7.64 | +10.42 | -14.58 | +27.08 | +10.76 | +4.51 | +0.00 |
| `multi_dim_knapsack` | +8.68 | +1.04 | -11.46 | +36.46 | +13.89 | +0.00 | +0.00 |
| `ode_stiff_robertson` | +15.45 | +11.98 | -13.02 | +47.40 | +21.18 | +4.86 | +7.47 |
| `qp` | -0.26 | -0.26 | +16.41 | -16.93 | +2.78 | -0.17 | -2.26 |
| `set_cover` | +3.95 | -13.41 | +26.17 | -0.91 | -0.52 | +8.68 | -0.69 |
| `sparse_pca` | +17.36 | +31.25 | -10.42 | +31.25 | +13.89 | +13.89 | +0.00 |

## Held-out differences by task

| Task | Pooled | vs DDD | vs KKK | vs GGG | KG | DK | DG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ae_circle_packing_rectangle` | +16.67 | +14.58 | -4.17 | +39.58 | +20.14 | +7.64 | +0.52 |
| `ae_circle_packing_square` | +5.08 | +23.83 | -34.51 | +25.91 | +6.77 | -1.56 | +0.00 |
| `ae_heilbronn_convex` | -0.61 | +19.53 | -22.14 | +0.78 | -2.08 | +2.08 | -3.47 |
| `ae_heilbronn_triangle` | +31.94 | +39.58 | +6.25 | +50.00 | +25.00 | +19.79 | -1.74 |
| `adrs_cant_be_late` | +29.17 | +22.92 | +58.33 | +6.25 | +31.60 | -4.69 | +13.89 |
| `adrs_cloudcast` | +16.67 | +23.96 | +0.00 | +26.04 | +20.83 | +4.86 | +17.88 |
| `adrs_llm_sql` | -1.22 | -4.69 | -23.44 | +24.48 | -1.56 | +3.99 | -7.47 |
| `adrs_txn_scheduling` | -14.41 | -6.77 | -24.48 | -11.98 | -25.00 | -3.99 | -4.69 |

### Native held-out differences

Each row uses its own benchmark objective. The units differ across tasks, so we report native differences separately and aggregate only percentile differences.

| Task | Pooled | vs DDD | vs KKK | vs GGG | KG | DK | DG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ae_circle_packing_rectangle` | +0.00718249 | +0.00309518 | +0.0007465 | +0.0177058 | +0.00930996 | +0.00200466 | +0.00054845 |
| `ae_circle_packing_square` | +0.00134167 | +0.00580081 | -0.0080941 | +0.00631829 | +0.00178901 | -0.00039099 | -0.000468208 |
| `ae_heilbronn_convex` | +2.70063e-05 | +0.00299949 | -0.00428996 | +0.00137149 | -0.00014214 | +0.000245819 | -0.000223053 |
| `ae_heilbronn_triangle` | +0.00195873 | +0.002733 | +0.000207728 | +0.00293547 | +0.00148289 | +0.00138165 | -0.000420311 |
| `adrs_cant_be_late` | +4.71028 | +5.86276 | +6.37476 | +1.89332 | +3.85868 | -0.0875047 | +3.60268 |
| `adrs_cloudcast` | +0.375831 | +0.467719 | -0.0220512 | +0.681825 | +0.420585 | +0.0931484 | +0.445086 |
| `adrs_llm_sql` | +0.0304475 | -0.372762 | -2.44126 | +2.90537 | -0.133703 | +0.535436 | -0.607934 |
| `adrs_txn_scheduling` | -81.652 | -35.496 | -154.072 | -55.3879 | -133.668 | -43.6897 | -22.4752 |

## Task results

Original pooled comparison. Errors count calls with `finish_reason=error` out of 48.

| Suite | Task | Same family | Mixed | Difference | Errors |
|---|---|---:|---:|---:|---:|
| AlphaEvolve | `ae_circle_packing_rectangle` | 63.19 | 83.33 | +20.14 | 1 |
| AlphaEvolve | `ae_circle_packing_square` | 77.78 | 77.08 | -0.69 | 0 |
| AlphaEvolve | `ae_heilbronn_convex` | 79.86 | 76.56 | -3.30 | 0 |
| AlphaEvolve | `ae_heilbronn_triangle` | 67.36 | 83.33 | +15.97 | 0 |
| AlphaEvolve | `ae_second_autocorr` | 67.36 | 81.77 | +14.41 | 7 |
| ALE-Bench | `ahc002` | 66.67 | 81.77 | +15.10 | 0 |
| ALE-Bench | `ahc004` | 79.17 | 77.08 | -2.08 | 4 |
| ALE-Bench | `ahc005` | 78.47 | 76.30 | -2.17 | 0 |
| ALE-Bench | `ahc006` | 65.97 | 80.21 | +14.24 | 0 |
| ALE-Bench | `ahc007` | 72.92 | 78.39 | +5.47 | 1 |
| ALE-Bench | `ahc009` | 67.36 | 83.33 | +15.97 | 1 |
| ALE-Bench | `ahc010` | 53.47 | 83.33 | +29.86 | 9 |
| ALE-Bench | `ahc012` | 76.39 | 76.69 | +0.30 | 8 |
| ADRS | `adrs_cant_be_late` | 67.36 | 83.33 | +15.97 | 0 |
| ADRS | `adrs_cloudcast` | 60.42 | 83.33 | +22.92 | 0 |
| ADRS | `adrs_llm_sql` | 79.86 | 75.91 | -3.95 | 0 |
| ADRS | `adrs_txn_scheduling` | 67.36 | 78.12 | +10.76 | 0 |
| AlgoTune | `cholesky_factorization` | 72.22 | 77.86 | +5.64 | 1 |
| AlgoTune | `communicability` | 77.08 | 77.86 | +0.78 | 0 |
| AlgoTune | `convolve2d_full_fill` | 71.53 | 79.17 | +7.64 | 1 |
| AlgoTune | `graph_coloring_assign` | 71.53 | 79.43 | +7.90 | 0 |
| AlgoTune | `lasso` | 78.47 | 76.56 | -1.91 | 6 |
| AlgoTune | `max_flow_min_cost` | 63.19 | 83.33 | +20.14 | 0 |
| AlgoTune | `minimum_volume_ellipsoid` | 71.53 | 79.17 | +7.64 | 1 |
| AlgoTune | `multi_dim_knapsack` | 71.53 | 80.21 | +8.68 | 3 |
| AlgoTune | `ode_stiff_robertson` | 65.28 | 80.73 | +15.45 | 13 |
| AlgoTune | `qp` | 77.08 | 76.82 | -0.26 | 1 |
| AlgoTune | `set_cover` | 74.31 | 78.26 | +3.95 | 0 |
| AlgoTune | `sparse_pca` | 65.97 | 83.33 | +17.36 | 1 |

## Reproduce

Use Python 3.10+ and a Git clone containing the [historical runs](https://github.com/AI4Collaboration/SwarmHetero/tree/e7c41628a36786d92bcc5c0b916349db09585123c22536978311de696ad49a21/results) and cache. The [replay](../../scripts/replay_independent.py) checks six SHA-256 digests and uses only `V3_I12_K3_DKG4`. It makes no model calls and never executes submissions. The optional CSV lists every trio, zero-based agent indices, one-based winner round, dev rank, raw outcome and held-out rank where available.

```bash
python3 -m unittest discover -s tests -p 'test_replay_independent.py'
python3 scripts/replay_independent.py --winners winners.csv > replay.md
diff -u results/independent_regrouping/README.md replay.md
```
