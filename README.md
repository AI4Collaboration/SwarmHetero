# SwarmHetero

**Does mixing model families help a self-organizing LLM swarm? Can one family recover that gain by varying prompts or sampling temperatures?**

## Setting

**3 agents × 16 rounds.** The mixed team uses one agent each from DeepSeek-V4.1-Flash (D), Kimi-K3.1-Pro (K) and GLM-5.3-Flash (G). We compare **DKG with the mean of DDD, KKK and GGG** on each task. All four teams use neutral prompts, temperature 0.4 and requested reasoning effort `high`.

Agents share code, notes, scores and errors on an anonymous board. Nobody assigns roles or directs revisions. The evaluator selects the best submission by development score, then tests it on held-out cases.

## Justification

[Malone et al. (2010)](https://cci.mit.edu/genome-of-collective-intelligence/) distinguish **who contributes** from **how they work together** in collective intelligence systems. We test these separately:

- **Who:** [Hong and Page (2004)](https://pmc.ncbi.nlm.nih.gov/articles/PMC528939/) show how different search strategies can help groups escape local optima. We test whether mixing model families helps, then ask whether varying prompts or temperature is enough.
- **How:** In [Malone and Crowston’s coordination theory (1994)](https://crowston.syr.edu/bibcite/reference/6660), coordination means managing dependencies between activities. The board lets one agent build on another’s solution. In the independent control, agents see only their own history.

**Why these three?** In our [earlier four-family study](results/cross_benchmark/swarm_report.md), DeepSeek led on AlphaEvolve, Kimi on ADRS and ALE-Bench, and GLM on AlgoTune under the original timer. Nemotron ranked last on all four. Three seats give each retained family equal weight. The 16-round setting showed the largest family gap below.

## Results so far

**[100 tasks, 3 × 4](results/v3_analysis/v3_meta.json).** With the original timer, mean normalized scores rose from **43.8** for one family to **56.3** for two and **57.1** for three. The difference between two and three was inconclusive (`p = 0.65`).

**40 matched tasks, 48 calls per team.** After [re-timing AlgoTune submissions on distinct inputs](results/v3_analysis/algotune_fresh_v2_audit.json), DKG beat the single-family mean on 27 tasks, lost on 12 and tied on one at 3 × 16. Scores are normalized within each task (0–100), not percentages solved.

| Agents × rounds | One family | Three families | Paired gain (95% CI) | p |
|---|---:|---:|---:|---:|
| 12 × 4 | 55.3 | 62.5 | +7.3 [−4.1, 18.5] | 0.096 |
| 6 × 8 | 53.7 | 54.8 | +1.1 [−9.9, 11.7] | 0.752 |
| **3 × 16** | **50.1** | **69.8** | **+19.7 [10.1, 29.6]** | **0.00032** |

**Did the teams search differently?** We adapted [Yang et al.’s effective channel count](https://arxiv.org/abs/2602.03794) to measure [diversity in valid code](results/v3_analysis/mechanisms_v3.json). Mixed teams started higher (1.66 vs. 1.56), but both averaged 1.18 by round 16. A separate 28-task comparison at 12 × 4 did not establish that the board helped mixed teams more (`p = 0.162` after re-timing).

## Experiment plan

**Not yet measured:** can one family recover the mixed-team gain? We chose AlphaEvolve and ALE-Bench because DKG previously won on [11 of 16 and 7 of 8 tasks](docs/GUIDE.md#reproducing-the-historical-comparisons), respectively.

1. Run fresh baselines and vary either prompts (explore, optimize, audit) or temperature (0.1, 0.4, 0.9) within each family. Leave `top_p` and `top_k` at provider defaults.
2. Compare each mix with its [matched fixed settings](docs/GUIDE.md). For each benchmark where DKG beats the baseline, report how much of that gain each alternative recovers.

## Reproduce and preview

```bash
bash scripts/setup_env.sh
.venv/bin/python -m swarm_diversity.analysis v3
.venv/bin/python -m swarm_diversity.analysis iso_audited
.venv/bin/python scripts/run.py --preset screen --dry-run
```

No model requests. See the [experiment guide](docs/GUIDE.md) for scoring, controls and execution.
