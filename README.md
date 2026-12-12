# SwarmHetero

**How much does heterogeneity matter in self-organizing LLM swarms, and how much of that gain comes from model weights versus prompts or decoding?**

## Settings

SwarmHetero compares self-organizing teams of DeepSeek, Kimi and GLM agents on tasks with automatic evaluators. Agents interact through an anonymized shared board of code, dev scores, notes and failure tags from earlier rounds. Model identities are hidden and no roles or workflows are assigned.

- **Weight heterogeneity (completed V3 study, 1,695 runs across 100 tasks):** Measures cross-family heterogeneity ($K_w = 1 \to 2 \to 3$), swarm scaling ($N = 3 \to 18$), and 48-call width-vs-depth trade-offs across ADRS (4), AlphaEvolve (16), AlgoTune (55) and ALE-Bench (25).
- **Prompt and decoding comparison (staged study, 3 agents × 16 rounds):** Defaults to **AlphaEvolve-16 + ALE-Bench-8 (24 tasks)** where cross-family diversity has strong verified effects (`p = 0.0245` and `p = 0.0156`), zero repeated-input caching artifacts, and fast deterministic verification. Starts with a 10-condition `screen` (240 runs), gating fixed-prompt (`controls_prompt`), fixed-temperature (`controls_decode`), and 3-condition `combined` runs on observed gains.

Preview locally without a key or model calls (Python 3.10+, Linux):

```bash
bash scripts/setup_env.sh
.venv/bin/python scripts/run.py --preset screen --dry-run
```

The runner only sends requests with `--execute` and an explicit budget. See the [experiment guide](docs/GUIDE.md) for controls, staged presets, isolation and resume behavior.

## Findings

**Prompt and decoding comparisons are ready to run (`TBD`).** The following results come from the completed weight-heterogeneity V3 study:

- Across [100 tasks](results/v3_analysis/v3_meta.json) at 3 agents × 4 rounds, mean 0–100 normalized OOD scores rose from **43.8** ($K_w=1$) to **56.3** ($K_w=2$, $p = 3.1 \times 10^{-5}$) and **57.1** ($K_w=3$, $p = 6.2 \times 10^{-4}$); the difference between two and three families was inconclusive ($p = 0.65$).
- Across [40 tasks](results/v3_analysis/v3_iso_meta.json) at 3 agents × 16 rounds, three families scored **71.6 vs. 49.5** ($p = 4.4 \times 10^{-5}$) on archived timings, and **69.8 vs. 50.1** (**+19.7**, 27W–12L, $p = 3.2 \times 10^{-4}$) after offline single-shot [`fresh_v2` re-evaluation](results/v3_analysis/algotune_fresh_v2_audit.json) of all 192 historical AlgoTune-12 champions (removing repeated-input memoization: `N=3×R=16` OOD `73.9×` vs. `48.3×`, Test `106.4×`). Verified gains also hold on ALE-Bench-8 (**+455 Elo**, $p = 0.0156$) and AlphaEvolve-16 ($p = 0.0245$). The 28-task communication interaction was not statistically significant ($p = 0.135$).
