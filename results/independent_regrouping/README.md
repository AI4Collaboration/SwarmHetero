# Selecting from independent agents

**Mixed trios ranked higher on 22 of 29 tasks.** Same-family trios ranked higher on 7. There were 0 ties. Across tasks, the mean gain was **+9.03 development percentile points**.

All 29 tasks used independent agents. Each agent could refine its own work over four rounds and had no access to peer solutions or notes. The win count measures what happened when we regrouped the finished submissions for selection.

## How we counted a win

For each task we kept the best development submission from each of four DeepSeek, four Kimi and four GLM agents. We ranked the 12 submissions within the task. The percentile counts all lower scores plus half of tied scores, including the submission itself, divided by 12 and multiplied by 100. All-invalid histories rank last.

We picked the best submission in each of 64 possible mixed trios (one from each family) and each of 12 possible same-family trios. Each agent has the same chance of inclusion under both rules. A positive difference in average winner percentile counts as one mixed win. Each task gets one vote.

The mean gain was +8.40 on the 14 tasks without transport errors and +9.94 on the 17 tasks outside AlgoTune. These exploratory comparisons use development scores for both selection and evaluation. They leave the effect of communication and performance on held-out tests open.

## Task results

The last column counts calls with `finish_reason=error` out of 48. Values are rounded after comparing.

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

From a clone with [the archived inputs](https://github.com/AI4Collaboration/SwarmHetero/tree/e7c41628a36786d92bcc5c0b916349db09585123c22536978311de696ad49a21/results) in its Git history, run [the replay](../../scripts/replay_independent.py) with Python 3.10+ and Git. It checks the four compressed archives and reads only `V3_I12_K3_DKG4` records for the analysis. It never runs submitted programs or calls a model.

```bash
python3 scripts/replay_independent.py
```
