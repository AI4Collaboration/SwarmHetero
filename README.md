# SwarmHetero

**Does mixing model families help a self-organizing LLM swarm? Can one family recover that gain by varying prompts or sampling temperatures?**

[Results so far](#results-so-far) · [Experiment plan](#experiment-plan) · [Reproduce](#reproduce-and-preview) · [Guide](docs/GUIDE.md)

## Setting

**3 agents × 16 rounds.** The mixed team uses one agent each from DeepSeek-V4.1-Flash (D), Kimi-K3.1-Pro (K) and GLM-5.3-Flash (G). We compare **DKG with the mean of DDD, KKK and GGG** on each task. All four teams use neutral prompts, temperature 0.4 and requested reasoning effort `high`.

Agents share code, notes, scores and errors on an anonymous board. Nobody assigns roles or directs revisions. The evaluator selects the best submission by development score, then tests it on held-out cases.

[![Four benchmark suites, balanced team compositions and possible patterns of collaboration](paper_figures/fig1_main_framework.png)](paper_figures/fig1_main_framework.pdf)

<details>
<summary>Inside a swarm: a four-round trace and possible collaboration patterns</summary>

**One recorded run.** All three families took the lead at different points on [1D Wasserstein distance](results/v3_algotune_n3/runs.jsonl.gz). The displayed speedups use the original timer.

[![Per-agent submissions, compiler failures and revisions across four rounds](paper_figures/fig2_swarm_record.png)](paper_figures/fig2_swarm_record.pdf)

**Interpretation.** These are possible behaviors, not assigned roles or measured frequencies.

[![Contrasting examples of search, division of labor and peer review](paper_figures/fig3_emergent_modes.png)](paper_figures/fig3_emergent_modes.pdf)

</details>

## Justification

[Malone et al. (2010)](https://cci.mit.edu/genome-of-collective-intelligence/) distinguish **who contributes** from **how they work together** in collective intelligence systems. We test these separately:

- **Who:** [Hong and Page (2004)](https://pmc.ncbi.nlm.nih.gov/articles/PMC528939/) show how different search strategies can help groups escape local optima. We test whether mixing model families helps, then ask whether varying prompts or temperature is enough.
- **How:** In [Malone and Crowston’s coordination theory (1994)](https://crowston.syr.edu/bibcite/reference/6660), coordination means managing dependencies between activities. The board lets one agent build on another’s solution. In the independent control, agents see only their own history.

**Why these three?** In our [earlier four-family study](results/cross_benchmark/swarm_report.md), DeepSeek led on AlphaEvolve, Kimi on ADRS and ALE-Bench, and GLM on AlgoTune under the original timer. Nemotron ranked last on all four. Three seats give each retained family equal weight. The 16-round setting showed the largest family gap below.

## Results so far

**At 3 × 16, DKG gained 19.7 points** over the single-family mean across 40 tasks: 27 wins, 12 losses and one tie. Scores are normalized within each task and comparison (0–100), not percentages solved.

[![100-task team comparison, audited 48-call results and round-by-round score and diversity](paper_figures/fig4_empirical_results.png)](paper_figures/fig4_empirical_results.pdf)

**40 matched tasks · 48 calls per team.** Panel B and the table use [single-shot AlgoTune timings](results/v3_analysis/algotune_fresh_v2_audit.json) on distinct inputs. The audit re-timed previously selected submissions, not the search itself.

| Agents × rounds | One family | Three families | Paired gain (95% CI) | p |
|---|---:|---:|---:|---:|
| 12 × 4 | 55.3 | 62.5 | +7.3 [−4.1, 18.5] | 0.096 |
| 6 × 8 | 53.7 | 54.8 | +1.1 [−9.9, 11.7] | 0.752 |
| **3 × 16** | **50.1** | **69.8** | **+19.7 [10.1, 29.6]** | **0.00032** |

**100 tasks · 3 × 4, original timer.** Most of the gain came from adding a second family. The two- versus three-family difference was inconclusive (`p = 0.65`).

| Families | Mean score | Mean rank ↓ | Valid code K* | p vs. one family |
|---|---:|---:|---:|---:|
| 1 | 43.8 | 4.40 | 2.96 | — |
| 2 | 56.3 | 3.73 | 3.22 | 0.000031 |
| 3 | **57.1** | **3.63** | **3.34** | 0.00062 |

<details>
<summary>V3 · Per-benchmark scores and scaling from 3 to 18 agents</summary>

| Families | ADRS (4) | AlphaEvolve (16) | AlgoTune (55) | ALE-Bench (25) |
|---|---:|---:|---:|---:|
| 1 | 54.0 | 49.0 | 38.6 | 50.3 |
| 2 | 64.4 | **68.7** | 51.2 | 58.5 |
| 3 | **70.0** | 56.8 | **54.4** | **61.1** |

![Three-family progression on 100 tasks and four-round scaling on 40 tasks](results/v3_analysis/fig_v3_main.png)

**Four rounds at each size.** The 18-agent extension covers only ADRS and AlphaEvolve. Each task set is normalized separately.

| Agents | One family (40 tasks) | Three families (40) | One family (20 tasks) | Three families (20) |
|---|---:|---:|---:|---:|
| 3 | 45.6 | 49.9 | 53.8 | 58.2 |
| 6 | 60.9 | 66.5 | 63.5 | 68.5 |
| 12 | 63.6 | 75.8 | 67.0 | 73.4 |
| 18 | — | — | 72.1 | 77.1 |

[Full table (CSV)](results/v3_analysis/v3_ladder.csv) · [Paired tests](results/v3_analysis/v3_report.md) · [Source data](results/v3_analysis/v3_meta.json)

</details>

<details>
<summary>Search dynamics · Code diversity, failures and coordination</summary>

We adapt [Yang et al.’s effective channel count](https://arxiv.org/abs/2602.03794) to valid code. K* describes diversity in submissions, not the number of models. At 3 × 16 the mixed teams started more diverse, then converged to a similar K* with higher development scores.

| Indicator · 40 tasks | One family | Three families |
|---|---:|---:|
| Valid code K*, rounds 1 / 2 | 1.56 / 1.44 | 1.66 / 1.64 |
| Valid code K*, round 16 | 1.18 | 1.18 |
| Best development score, round 16 | 70.9 | 84.2 |
| Rounds with no valid submission | 3.49% | 1.25% |
| Changes in the leading family per run | 0 | 5.33 |

At 12 × 4, cross-family code matches rose from **7.3% without a board to 52.1% with a board** on 29 paired tasks. Similarity alone cannot establish copying. The separate 28-task score comparison did not establish that sharing helped mixed teams more (`p = 0.162` after re-timing).

[Mechanism data](results/v3_analysis/mechanisms_v3.json) · [Selection vs. communication audit](results/v3_analysis/offline_decomposition_report.md) · [How scores are computed](docs/GUIDE.md#reproducing-the-historical-comparisons)

</details>

<details>
<summary>AlgoTune · Original figure and corrected held-out speedups</summary>

**Historical figure, original timer.** Repeated inputs could reward memorization. The 3 × 16 gap in panel A was +22.2 points before the audit and +19.7 afterward.

![Original 48-call scores, width and depth probes, and shared versus independent teams before re-timing](results/v3_analysis/fig_v3_iso_optimality.png)

**AlgoTune-12 geometric mean speedup.** Each cell shows one family / three families.

| Configuration | Original OOD | Audited OOD | Audited test |
|---|---:|---:|---:|
| Independent 12 × 4 | 46.7× / 85.5× | 38.4× / 42.4× | 31.7× / 38.4× |
| Shared 12 × 4 | 35.5× / 166.5× | 33.1× / 44.3× | 40.4× / 41.2× |
| Shared 6 × 8 | 53.2× / 176.9× | 25.6× / 61.4× | 29.0× / 56.0× |
| Shared 3 × 16 | 93.0× / 225.4× | 48.3× / 73.9× | 46.9× / 106.4× |

[Original report](results/v3_analysis/v3_iso_report.md) · [Original data](results/v3_analysis/v3_iso_meta.json) · [192 re-evaluations](results/v3_analysis/algotune_fresh_v2_audit.json)

</details>

<details>
<summary>Earlier four-family study · Results with Nemotron</summary>

These historical scores use within-task **z-scores**, not the V3 0–100 scale. Teams had four agents and three rounds.

| Families | Overall | ADRS | AlphaEvolve | AlgoTune | ALE-Bench |
|---|---:|---:|---:|---:|---:|
| 1 | −0.226 | −0.237 | −0.345 | −0.225 | −0.151 |
| 2 | +0.015 | −0.012 | +0.040 | −0.023 | +0.088 |
| 3 | +0.171 | +0.036 | +0.244 | +0.184 | +0.118 |
| 4 | +0.188 | +0.828 | +0.324 | +0.209 | −0.046 |

![Earlier four-family progression, effective code diversity and code similarity](results/cross_benchmark/fig_swarm_main.png)

![Earlier results by benchmark and scaling from four to sixteen agents](results/cross_benchmark/fig_swarm_benchmarks_and_scaling.png)

[Full table (CSV)](results/cross_benchmark/table_swarm_ladder.csv) · [Report](results/cross_benchmark/swarm_report.md) · [Source data](results/cross_benchmark/swarm_meta.json)

</details>

## Experiment plan

**Not yet measured:** can one family recover the mixed-team gain? We chose AlphaEvolve and ALE-Bench because DKG previously won on [11 of 16 and 7 of 8 tasks](docs/GUIDE.md#reproducing-the-historical-comparisons), respectively.

1. Run fresh baselines and vary either prompts (explore, optimize, audit) or temperature (0.1, 0.4, 0.9) within each family. Leave `top_p` and `top_k` at provider defaults.
2. Compare each mix with its [matched fixed settings](docs/GUIDE.md). For each benchmark where DKG beats the baseline, report how much of that gain each alternative recovers.

## Reproduce and preview

```bash
python3 scripts/run.py --preset screen --dry-run  # Python 3.10+, no install
bash scripts/setup_env.sh                         # Core analysis and default study
.venv/bin/python -m swarm_diversity.analysis v3
.venv/bin/python -m swarm_diversity.analysis iso_audited
```

No model requests. See the [guide](docs/GUIDE.md#preview-run-and-resume) for a code-only checkout, optional packages and execution.
