# SwarmHetero

**Does mixing model families improve a self-organizing LLM swarm, how much comes from cross-family refinement vs. pure selection, and can one family recover that gain via prompts or temperature?**

## Final KG vs KKK experiment

[Results and offline replay](results/kg_vs_kkk/README.md) · In 32 matches across eight AlphaEvolve tasks, mixed teams won three task-level comparisons with sharing enabled. The mean margin fell from +6.62 to −0.18 points when we left out Hermite. Neither decision threshold passed. We are closing this configuration as an exploratory result.

## Setting

- **Roster (`3 agents × 16 rounds`, 48 calls/room):** DeepSeek-V4.1-Flash (`D`), Kimi-K3.1-Pro (`K`), and GLM-5.3-Flash (`G`) at temperature `0.4`, `reasoning=high`, and uniform `max_tokens=65536`.
- **Unified `shared_full` board:** Shows all top 3 distinct verified solutions in full (up to 24,000 chars each) and full 1,200-char peer notes while keeping the system prompt, task header, and board byte-identical across peers for KV-prefix cache hits.
- **Primary benchmarks:** `AlphaEvolve-16` + `ALE-Bench-8` (optional `AlgoTune-12` under `fresh_v2` single-shot timing and `ADRS-4`).

## Gate 1 POC & Step A findings ([full report](results/poc_ale5/poc_report.md))

On the canonical 5-task ALE-Bench prefix (`ahc002`, `ahc006`, `ahc009`, `ahc010`, `ahc004`; `$122.80` total spent across Gate 1 + Step A, `$875.27` remaining):

- **Pure selection without communication (`C2 - C1`, exact 27-triplet regrouping of isolated `T0`):** **+91.5 Elo** (`2447.0` vs. `2355.5`, **5W-0L**, `p = 0.0625`).
- **`compact` truncation bug fixed:** Old `compact` (`code_budget = 18000`) dropped secondary solutions on **143/146 (97.9%)** of ALE-Bench rounds (and **84.3%** of AlphaEvolve rounds), giving `2309.0` Elo.
- **Step A (`shared_full` full-top-3 board) triggered the stop/pivot gate:** `shared_full` restored peer communication (`73-90%` note rate, `29-60%` citations) and beat `C2` on 3/5 tasks (`ahc002 +112`, `ahc009 +51`, `ahc004 +316`), yet mean Elo (`2367.5`) still trailed no-comm `C2` (`2447.0`, `-79.5` Elo) due to premature 3-agent convergence (`ahc006`) and public-5-seed overfitting (`ahc010`, `-624` Elo).
- **Runtime optimizations applied:** Unified `shared_full` board, uniform `max_tokens=65536`, dedicated HTTP/1.1 SSE pooling + `msgspec` fast-path serialization, optional `SWARM_PROVIDER_ORDER` routing, per-model concurrency `48` with AIMD, `180s` SSE token-stall watchdog, and parallel deduplicated `per_agent_ood` finalization.

## Next-step options (within remaining `$875` balance)

1. **Option 1 — Test `decomp` on deterministic `AlphaEvolve` (no 5-seed dev overfitting):** Run 5-6 canonical AlphaEvolve tasks (`~$55-65`) to test whether `shared_full` `DKG` beats `C2` when the dev verifier is exact rather than a noisy 5-seed sample.
2. **Option 2 — Test intermittent / island communication on ALE-Bench:** Keep the same 9-agent (`3D+3K+3G`) setup but sync across families every 4 rounds (instead of every round) so heterogeneous agents retain branch diversity and avoid collapsing onto 5-seed dev hacks.

## Quickstart

```bash
python3 scripts/run.py --preset decomp --benchmarks alebench --dry-run
bash scripts/setup_env.sh
.venv/bin/python -m swarm_diversity.analysis decomp --results-dir runs/r1_shared
```

See [docs/GUIDE.md](docs/GUIDE.md) for presets, pricing, and benchmark details.
