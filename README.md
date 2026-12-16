# SwarmHetero

**Does mixing model families help a self-organizing LLM swarm, how much comes from cross-family refinement versus pure selection, and can one family recover that gain with prompts or temperature?**

[Audited results](#audited-results) · [Gate 1 POC & bug fix](#gate-1-poc--protocol-fix) · [Next-step plan](#next-step-plan) · [Guide](docs/GUIDE.md)

## Setting

**3 agents × 16 rounds (48 calls/room).** Mixed teams use one agent each from DeepSeek-V4.1-Flash (`D`), Kimi-K3.1-Pro (`K`), and GLM-5.3-Flash (`G`) at temperature `0.4`, `reasoning=high`, and uniform `max_tokens=65536`.

Agents share verified code, notes, scores, and errors on an anonymous board with no assigned roles or hierarchy. The unified shared-prefix board shows all top 3 distinct solutions in full (up to 24,000 chars each) and full 1,200-char peer notes while keeping the shared prefix byte-identical across peers for KV-cache reuse.

[![Four benchmark suites, balanced team compositions and possible patterns of collaboration](paper_figures/fig1_main_framework.png)](paper_figures/fig1_main_framework.pdf)

## Audited results

Across 40 matched tasks at 48 calls/team (with `fresh_v2` single-shot AlgoTune re-timing), **3 × 16 `DKG` gained +19.7 points** over the single-family mean (`27W-12L-1T`, `p = 0.00032`; normalized 0-100 within each task).

[![100-task team comparison, audited 48-call results and round-by-round score and diversity](paper_figures/fig4_empirical_results.png)](paper_figures/fig4_empirical_results.pdf)

| Agents × rounds | One family | Three families | Paired gain (95% CI) | p |
|---|---:|---:|---:|---:|
| 12 × 4 | 55.3 | 62.5 | +7.3 [-4.1, 18.5] | 0.096 |
| 6 × 8 | 53.7 | 54.8 | +1.1 [-9.9, 11.7] | 0.752 |
| **3 × 16** | **50.1** | **69.8** | **+19.7 [10.1, 29.6]** | **0.00032** |

- **Primary 24-task focus set (`3 × 16`, native held-out scores):** `DKG` beat the single-family mean on **11/16** AlphaEvolve tasks (`p = 0.0245`) and **7/8** ALE-Bench tasks (`+454.6` Elo, `2834.3` vs. `2379.6`, `p = 0.0156`).
- **Offline communication & selection audit ([full report](results/v3_analysis/offline_decomposition_report.md)):**
  - All 40 archived `3 × 16` `DKG` runs communicated actively (`0/40` silent runs, 79-97% note rate, 31-62% explicit cross-family citations vs. `0.0%` in independent `I12_R4`).
  - Multi-hop AST ancestor lineage (`cosine >= 0.65`) traced through >=2 families in **35/40 (87.5%)** `3 × 16` `DKG` champions (no-board `I12_R4` false-positive rate: **2/29 = 6.9%**).
  - On the 24 primary tasks, **82.9% (+26.2 / +31.7 pts, `p = 0.00297`)** of the `DKG` OOD gain already appeared in each individual family agent inside `DKG` relative to its own 3-agent homogeneous room `F3`, including **+345 to +551 Elo** for every family individually on ALE-Bench.

Compact verified artifacts live in `results/v3_analysis/` ([offline decomposition](results/v3_analysis/offline_decomposition.json), [per-agent OOD cache](results/v3_analysis/per_agent_ood_eval.json), [mechanisms](results/v3_analysis/mechanisms_v3.json), [AlgoTune audit](results/v3_analysis/algotune_fresh_v2_audit.json)). Raw historical trajectories remain preserved in Git history (`v1-traces` / commit `5cf0187`).

## Gate 1 POC & protocol fix

We ran a lean 5-task ALE-Bench Gate 1 POC (`ahc002`, `ahc006`, `ahc009`, `ahc010`, `ahc004`; 25 runs, 1,200 calls, `$82.46` saved-record spend, `0` rate limits; [POC report](results/poc_ale5/poc_report.md)):

- **Pure selection without communication (`C2 - C1`, exact 27-triplet regrouping of isolated `T0`):** **+91.5 Elo** (`2447.0` vs. `2355.5`, **5W-0L**, `p = 0.0625`).
- **Critical bug caught before full spend:** The old `--context compact` default (`code_budget = 18000`, `max_note_chars = 320`) dropped solutions #2 and #3 on **143/146 (97.9%)** of ALE-Bench rounds (and **84.3%** of AlphaEvolve rounds), cutting note rate from `76.2%` to `46.4%` and cross-family citations from `45.8%` to `11.1%`, which dropped `compact` `DKG` to `2309.0` Elo vs. `2757.0` historical `full` `DKG`.
- **Runtime optimizations applied from live telemetry:**
  1. Replaced `compact` vs. `full` with one **unified shared-prefix full-top-3 board** (all 3 solutions up to 24k chars each + full 1,200-char notes + byte-identical prefix across peers).
  2. Unified `max_tokens = 65536` across all 3 models (eliminated `57/1200` runaway `128k` `length` loops that produced `0/57` valid AC submissions).
  3. Lifted GLM concurrency cap from `12` to `48` (backed by AIMD on 429) and added a `180s` SSE token-stall watchdog (`480s` total request cap).

## Next-step plan

1. **Step A (`~$38`, 10 runs):** Re-run only the 2 `DKG` rooms (`DKG` + `DKG_REP1`) on the same 5 ALE-Bench tasks under the fixed shared-prefix full-top-3 board to confirm recovery against `C2 = 2447.0` and old `compact` `C4 = 2309.0`.
2. **Step B (`~$190-210`, only if Step A beats `C2` cleanly):** Complete `decomp_full` on all 8 ALE-Bench tasks (`T0`, `T1`, `T2`) for exact 48-call `C1..C4` (`DiD`) and 144-call `P0/P1/P2` (`P2 - P1`).
3. **Step C (`~$200` + `~$280`, gated):** Run single-family Prompt and Temperature substitution on ALE-Bench-8, then replicate on AlphaEvolve-16.

## Quickstart

```bash
python3 scripts/run.py --preset decomp --benchmarks alebench --dry-run  # stdlib only
bash scripts/setup_env.sh                                               # install core + tests
.venv/bin/python -m swarm_diversity.analysis decomp --results-dir runs/r0
```
