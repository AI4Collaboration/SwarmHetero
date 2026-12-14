# SwarmHetero

**How much does mixing model families improve a self-organizing LLM swarm, and how much of that gain can one family recover by varying prompts or sampling temperatures?**

## Setting

**3 agents × 16 rounds = 48 model calls per team per task.** The default follow-up compares teams on 24 tasks: 16 mathematical constructions from AlphaEvolve and 8 programming contests from ALE-Bench.

**Main comparison.** The mixed team ($K_w=3$) uses one agent each from DeepSeek-V4.1-Flash, Kimi-K3.1-Pro and GLM-5.3-Flash. On each task, we compare its score with the mean of three single-family teams ($K_w=1$): all DeepSeek, all Kimi and all GLM. All four teams use neutral instructions, temperature 0.4 and requested reasoning effort `high`.

**How a run works.** Each round, agents submit code, leave notes, or both. The next round’s shared board shows code, scores, errors and notes under agent numbers, without model names. The evaluator selects the best submission across rounds using development scores, then tests it on held-out cases. We report AlphaEvolve’s construction score and ALE-Bench’s private Elo separately.

## Justification

- **Why DeepSeek, Kimi and GLM?** In the [earlier 100-task study](results/cross_benchmark/swarm_report.md), each had the highest mean single-family score on at least one benchmark: DeepSeek on AlphaEvolve, Kimi on ADRS and ALE-Bench, and GLM on AlgoTune under the original timer. Nemotron ranked last on all four. Retaining the other three lets us study different strengths without one unusually weak team pulling down the baseline.
- **Why three agents?** This is the smallest team with one member from each family. Averaging the three single-family baselines gives each family equal weight on both sides without assuming the models are equally strong.
- **Why a shared board?** Agents can adopt, challenge or ignore a peer’s idea. Without assigned roles or a prescribed workflow, we can observe how agents choose to coordinate.
- **Why 16 rounds?** At 48 calls, 3 × 16 allows 15 rounds of revision. In the [40-task comparison](results/v3_analysis/v3_iso_meta.json), the gap between mixed and single-family teams was largest at 3 × 16, ahead of 6 × 8 and 12 × 4. The budget matches calls, not tokens, cost or elapsed time.
- **Why these 24 tasks?** The mixed team previously won on [11 of 16 AlphaEvolve tasks and 7 of 8 ALE-Bench tasks](docs/GUIDE.md). Neither benchmark uses repeated-input speedup as its objective. This follow-up tests whether one family can recover a gain where we already observed it.
- **Why vary only temperature?** It changes how strongly sampling favors likely tokens. Leaving `top_p` and `top_k` unspecified lets us vary one sampling parameter at a time. The [temperature controls](docs/GUIDE.md) test whether mixing temperatures helps, not whether all decoding strategies have the same effect.

## What the default screen tests

**The prompt and temperature comparisons are planned, not reported results.** The `screen` preset runs 10 conditions per task, for 240 runs and 11,520 calls before retries.

| Team | What differs among the three agents? | Conditions per task |
|---|---|---:|
| Single-family baseline | Same model, prompt and temperature; separate responses | 3 |
| Mixed families | Model family only: DeepSeek, Kimi, GLM | 1 |
| Varied prompts | One family, three prompt preferences: explore, optimize, audit | 3 |
| Varied temperature | One family, neutral prompt, temperatures 0.1, 0.4 and 0.9 | 3 |

The screen asks which team scores higher. To distinguish the benefit of **variation** from the benefit of one particular prompt or temperature, the [follow-up controls](docs/GUIDE.md) also run teams where all three agents use the same setting. Model family is a proxy for different weights, not an intervention on weights alone.

## Evidence from the completed V3 study

The archive contains **1,695 runs** across ADRS (4 tasks), AlphaEvolve (16), AlgoTune (55) and ALE-Bench (25). Scores below are normalized from 0 to 100 within each task and comparison, not percentages of tasks solved.

- **[100 tasks, 3 agents × 4 rounds](results/v3_analysis/v3_meta.json).** Mean scores were **43.8, 56.3 and 57.1** for one, two and three families respectively. The two- versus three-family difference was inconclusive (`p = 0.65`).
- **[40 tasks, 3 agents × 16 rounds](results/v3_analysis/v3_iso_meta.json).** The mixed team scored **69.8 vs. 50.1** after the [AlgoTune timing audit](results/v3_analysis/algotune_fresh_v2_audit.json): **+19.7 points**, 27 wins, 12 losses and 1 tie (`p = 0.00032`). The original comparison was 71.6 vs. 49.5. The audit re-timed 192 previously selected AlgoTune submissions on distinct inputs; it did not rerun the search.
- **[28 tasks, 12 agents × 4 rounds](results/v3_analysis/v3_iso_meta.json).** Comparing shared and independent teams did not establish that communication benefits mixed teams more than single-family teams (interaction `p = 0.135` originally, `p = 0.162` after the timing audit).

## Reproduce and preview

On Linux with Python 3.10+, these commands require no model key and send no model requests:

```bash
bash scripts/setup_env.sh
.venv/bin/python -m swarm_diversity.analysis v3           # 100-task family comparison
.venv/bin/python -m swarm_diversity.analysis iso_audited  # 40-task comparison with corrected timings
.venv/bin/python scripts/run.py --preset screen --dry-run # Preview the 24-task follow-up
```

See the [experiment guide](docs/GUIDE.md) for exact model IDs, scoring, controls, isolation and resume behavior. The runner requires `--execute` and an explicit budget for live inference.
