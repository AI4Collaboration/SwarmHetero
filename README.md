# SwarmHetero

**At the same number of model calls, can varying prompts or temperature within one model family match the performance of mixing families?**

## Settings

SwarmHetero compares teams of DeepSeek, Kimi and GLM agents on tasks with automatic evaluators. Agents see a shared board of code, feedback and notes from earlier rounds. Model names are hidden and no one assigns roles.

The main comparison uses **3 agents × 16 rounds** on 12 AlgoTune and 8 ALE-Bench tasks. It compares one agent per family against three copies of one model using different prompts or temperatures. Fixed-prompt and fixed-temperature controls separate the effect of diversity from the quality of any single setting. Communication and team size are secondary checks.

Preview locally without a key or model calls (Python 3.10+, Linux):

```bash
bash scripts/setup_env.sh
.venv/bin/python scripts/run.py --preset screen --tasks graph_coloring_assign ahc002 --dry-run
```

The runner only sends requests with `--execute` and an explicit budget. See the [experiment guide](docs/GUIDE.md) for controls, costs, isolation and resume behavior.

## Findings

**Whether prompts or temperature can substitute for mixing families is still open.** The following results come from the earlier V3 study, not the new comparison.

- Across [100 tasks](results/v3_analysis/v3_meta.json) from ADRS, AlphaEvolve, AlgoTune and ALE-Bench, teams of three agents over four rounds averaged **43.8, 56.3 and 57.1** with one, two and three families, respectively. The difference between two and three was inconclusive (*p* = 0.65).
- On a [40-task subset](results/v3_analysis/v3_iso_meta.json), three families scored **71.6 vs. 49.5** for the average single-family team at 3 × 16. The 28-task communication comparison did not establish that mixing families changed the benefit of sharing a board (*p* = 0.135).

Scores are normalized from 0 to 100 within each task and comparison. The archive includes failed requests, and the old AlgoTune timer reused inputs. New runs time fresh inputs and stay separate from historical scores.
