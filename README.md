# SwarmHetero

**How much does mixing model families help a self-organizing LLM swarm? Can one family recover that gain by varying prompts or sampling temperatures?**

**[Results so far](#results-so-far):** At 3 agents × 16 rounds, the mixed team beat the single-family average by **19.7 points on a 0–100 scale** across 40 tasks after correcting AlgoTune timings. Whether one family can recover this gain is the [next experiment](#experiment-plan).

## Setting

**One run** is one team solving one task. The planned follow-up uses **3 agents × 16 rounds = 48 calls per run** on 24 tasks: 16 mathematical constructions from AlphaEvolve and 8 programming contests from ALE-Bench.

**Teams.** We use DeepSeek-V4.1-Flash (D), Kimi-K3.1-Pro (K) and GLM-5.3-Flash (G). On each task, the main comparison is **DKG vs. the mean of DDD, KKK and GGG**. These four teams use neutral instructions, temperature 0.4 and requested reasoning effort `high`. We match the number of calls, not tokens, dollars or elapsed time.

**Interaction and scoring.** Each round, agents submit code, leave notes, or both. The next round’s shared board shows code, scores, errors and notes under agent numbers, without model names. The evaluator selects the best submission across rounds using development scores, then tests it on held-out cases. Only development feedback goes back to agents.

## Justification

- **Why these three families?** In the [earlier four-family study](results/cross_benchmark/swarm_report.md), DeepSeek led the single-family teams on AlphaEvolve, Kimi on ADRS and ALE-Bench, and GLM on AlgoTune under the original timer. Nemotron ranked last on all four. Retaining the three benchmark leaders reduces the influence of an unusually weak baseline.
- **Why 3 × 16?** Three agents give each family one seat, matching its weight in the averaged baseline. The team gets 15 chances to revise its first attempt. This allocation showed the largest family gap among the three tested on all 40 tasks.
- **Why a shared board?** Agents can adopt, challenge or ignore a peer’s idea. No leader, roles or workflow are assigned.
- **Why these 24 tasks?** Both benchmarks showed an advantage for DKG and neither scores repeated-input speedup. This is a targeted test of whether one family can recover an observed gain, not a new estimate across all 100 tasks.
- **Why temperature only?** It changes how strongly sampling favors likely tokens. The client leaves `top_p` and `top_k` to provider defaults. The [decoding comparison](docs/GUIDE.md#what-the-decoding-comparison-measures) tests temperature variation, not all sampling strategies.

## Results so far

The V3 archive contains **1,695 runs** across ADRS (4 tasks), AlphaEvolve (16), AlgoTune (55) and ALE-Bench (25). The studies use overlapping task sets. Scores are normalized from 0 to 100 **within each task and comparison**. They are not percentages solved and should not be compared across tables.

### Do more model families help?

In the [100-task study](results/v3_analysis/v3_meta.json) with 3 agents × 4 rounds, most of the observed gain came from moving from one family to two.

| Families per team | Teams averaged per task | Mean score | Gain vs. one family (95% CI) |
|---|---|---:|---:|
| 1 | DDD, KKK, GGG | 43.8 | Baseline |
| 2 | DDK, KKG, GGD | 56.3 | +12.5 [7.0, 17.8] |
| 3 | DKG | 57.1 | +13.3 [5.9, 20.3] |

DKG beat the **average** single-family baseline (`p = 0.00062`). The comparisons with two families (`p = 0.65`) and with three Kimi agents (`p = 0.17`) were inconclusive. On the [85 tasks where every team had fewer than 25% failed API calls](results/v3_analysis/mechanisms_v3.json), the gain over the average baseline was +15.0 points. These results use the original AlgoTune timer.

### What changes at a fixed budget of 48 calls?

All three allocations used the same 40 tasks: 4 ADRS, 16 AlphaEvolve, 12 AlgoTune and 8 ALE-Bench. The table uses [audited AlgoTune timings](results/v3_analysis/algotune_fresh_v2_audit.json). At each size, the mixed team has equal numbers of D, K and G agents.

| Agents × rounds | One family | Three families | Paired gain (95% CI) | Wins / losses / ties | p |
|---|---:|---:|---:|---:|---:|
| 12 × 4 | 55.3 | 62.5 | +7.3 [−4.1, 18.5] | 26 / 12 / 2 | 0.096 |
| 6 × 8 | 53.7 | 54.8 | +1.1 [−9.9, 11.7] | 20 / 18 / 2 | 0.752 |
| **3 × 16** | **50.1** | **69.8** | **+19.7 [10.1, 29.6]** | **27 / 12 / 1** | **0.00032** |

Gains use unrounded scores. We bootstrap paired tasks for the confidence intervals and use two-sided Wilcoxon signed-rank tests for p-values. Each row compares families **at the same team size**. These tests do not establish that 3 × 16 is optimal.

**What the audit changed.** Repeated inputs could reward memorization. The `fresh_v2` audit re-timed 192 previously selected AlgoTune submissions on distinct inputs without rerunning the search. At 3 × 16, the [original 40-task gap](results/v3_analysis/v3_iso_meta.json) fell from +22.2 to +19.7 points. The audit did not cover the 100-task study above.

**What happened on the 24 follow-up tasks?** In the archived 3 × 16 runs, DKG beat the single-family mean on **11 of 16 AlphaEvolve tasks** (3 losses, 2 ties) and **7 of 8 ALE-Bench contests** (1 loss, +455 private Elo on average). These [historical results](docs/GUIDE.md#reproducing-the-historical-comparisons) informed task selection. The follow-up will generate fresh baselines.

**Did communication explain the gain?** At 3 × 16, [rounds with no valid submission](results/v3_analysis/mechanisms_v3.json) were less frequent for mixed teams (1.25% vs. 3.49%). That observation does not isolate the board’s effect. In a separate 28-task comparison at 12 × 4, the estimated extra benefit of sharing the board for mixed teams was +15.8 points after the audit (95% CI −5.6 to 37.8, `p = 0.162`). The interaction remains inconclusive.

## Experiment plan

**Next: `screen` on 24 tasks.** No prompt or temperature results are available yet. We will generate fresh responses for all 10 conditions per task:

| Team | Conditions per task | What changes |
|---|---:|---|
| Single-family baseline | 3 | DDD, KKK, GGG with neutral prompts at 0.4 |
| Mixed families | 1 | DKG with neutral prompts at 0.4 |
| Varied prompts | 3 | Within each family, agents receive different prompts (explore, optimize, audit), all at 0.4 |
| Varied temperature | 3 | Within each family, neutral prompts at 0.1, 0.4 and 0.9 |

For each alternative, average the three family scores on each task and compare that mean with both DKG and the neutral single-family mean. Report **AlphaEvolve held-out scores and ALE-Bench private Elo separately**. The screen can rank teams, but a gain could come from one particularly good setting rather than variation itself.

| Stage | When to run | New runs | New calls |
|---|---|---:|---:|
| `screen` | Start here with fresh baselines | 240 | 11,520 |
| `controls_prompt` | If varied prompts beat the neutral baseline, test each prompt repeated across all three agents | 216 | 10,368 |
| `controls_decode` | If varied temperatures beat the neutral baseline, add fixed 0.1 and 0.9 teams; reuse fixed 0.4 | 144 | 6,912 |
| `combined` | If one intervention recovers part of the gain, test both together | 72 | 3,456 |
| `communication` | Optional: repeat the four neutral teams without the shared board | 96 | 4,608 |

Choose stages manually. Counts are **incremental** for one repetition before retries, reusing completed runs in the same directory. The screen plus both fixed controls (`focus`) totals **600 runs / 28,800 calls**. The optional [full matrix](docs/GUIDE.md) (`three_axis`) includes all rows above plus six mixed-family prompt conditions per task: **912 runs / 43,776 calls in total**.

**How we will measure recovery.** Divide the average gain from varying prompts or temperature over the corresponding fixed settings by DKG’s gain over the neutral single-family mean on the same tasks. Report the ratio only when the family gain is positive. Missing controls mean `TBD`, not zero. This measures the effect of switching model families, not model weights in isolation.

## Reproduce and preview

On Linux with Python 3.10+, these commands require no model key and send no model requests:

```bash
bash scripts/setup_env.sh
.venv/bin/python -m swarm_diversity.analysis v3            # 100 tasks, original timer
.venv/bin/python -m swarm_diversity.analysis iso_audited   # 40 tasks, corrected timings
.venv/bin/python scripts/run.py --preset screen --dry-run  # Preview the next stage
.venv/bin/python -m swarm_diversity.analysis three_axis    # Follow-up coverage and results, if available
```

See the [experiment guide](docs/GUIDE.md) for exact model IDs, scoring, controls, isolation and resume behavior. The runner requires `--execute` and an explicit budget for live inference.
