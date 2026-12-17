# ALE-Bench 5-Task Gate 1 De-Risk POC Report

Zero-cherry-pick canonical prefix (`ALE_SCALE8_TASKS[:5]`: `ahc002`, `ahc006`, `ahc009`, `ahc010`, `ahc004`),
running `--preset decomp` (`T0` isolated `3D+3K+3G` + 2 fresh `DKG` rooms = 25 runs, 1,200 calls,
`$82.46` saved-record spend, `~$88` including retries, `0` HTTP 429 rate limits).

## 1. Per-task private Elo results (48-call rooms vs. 144-call isolated pool)

| Task | `I3_D3` | `I3_K3` | `I3_G3` | `C1` (`T0` homo) | `C2` (`T0` 27-triplet) | `P0` (9-agent `T0`) | Fresh `DKG` (`compact`) | Fresh `DKG_REP1` (`compact`) | `C4` (`compact` mean) | Historical `full` `F3` | Historical `full` `DKG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ahc002` | 2613 | 2613 | 1744 | 2323.3 | 2561.4 | 2613 | **2919** | **2733** | **2826.0** | 2742.0 | 2733 |
| `ahc006` | 3486 | 2783 | 3086 | 3118.3 | 3140.4 | 3486 | 3218 | 2872 | 3045.0 | 3233.3 | **3486** |
| `ahc009` | 3482 | 3482 | 3229 | 3397.7 | 3431.2 | 3482 | 2868 | **3482** | 3175.0 | 3397.7 | **3482** |
| `ahc010` | 343 | 800 | 829 | 657.3 | 695.4 | 343 | 208 | -110 | 49.0 | 324.7 | **1211** |
| `ahc004` | 1865 | 2365 | 2613 | 2281.0 | 2406.4 | 2613 | **2732** | 2168 | 2450.0 | 2528.0 | **2873** |
| **Mean** | — | — | — | **2355.5** | **2447.0** | **2507.4** | — | — | **2309.0** | **2445.1** | **2757.0** |

### Key paired contrasts (`run_decomp`)
- **Pure portfolio selection without communication (`C2 - C1`):** **+91.5 Elo** (95% CI `[+29.9, +172.4]`, **5W-0L-0T**, `p = 0.0625`). Selection diversity is consistent across all 5 tasks and lifts isolated search (`2355.5`) up to `2447.0` Elo.
- **Fresh `compact`-board `DKG` vs. no-communication `C2` (`C4 - C2`):** **-138.0 Elo** (2W-3L, `p = 0.625`), and **-448.0 Elo** below historical `full`-board `DKG` (`2757.0`).
- **Per-family lift inside `DKG` vs. solo `T0` agent:** GLM **+515.6 Elo** (5W-0L, `p = 0.0625`), DeepSeek **+343.9 Elo** (4W-1L, `p = 0.125`), Kimi **-38.5 Elo** (3W-2L).

## 2. Root-cause audit: why `compact` `DKG` underperformed historical `full` `DKG`

This POC caught a silent protocol defect in the old `--context compact` default before any large spend:

1. **Secondary solutions erased on 97.9% of rounds (`143/146` Round 2+ multi-agent rounds):** `compact_board()` enforced `code_budget = 18000` characters, while ALE-Bench C++20 solutions averaged `9,100-27,600` characters each (and archived AlphaEvolve Python solutions averaged `17,129` characters, dropping secondary solutions on `198/235 = 84.3%` of rounds). Once the #1 solution filled the budget, solutions #2 and #3 were omitted, collapsing the 3-agent swarm into a single-leader room where cross-family merging could not happen.
2. **Peer communication suppressed:** Compared against the historical `full`-board `DKG` runs on the same 5 tasks, `compact` cut `note_rate` from **76.2%** to **46.4%** (truncating notes at 320 chars vs. 1,200) and cut explicit cross-family `Agent X` citations from **45.8%** to **11.1%**.
3. **Public-5-seed overfitting on `ahc010`:** In `ahc010 DKG_REP1`, the public-dev leader got `67/100` private AC (`-110` Elo under strict non-AC scoring) while another peer in the same room reached `851` Elo. That single task accounted for `-646` Elo of the mean `C4 - C2` gap.

## 3. Runtime bottleneck audit (fixed in the codebase refactor)

| Model | Calls | `stop` median / p95 tokens | `length`-truncated calls | Valid AC among `length` calls | Median latency | Saved USD |
|---|---:|---|---:|---:|---:|---:|
| DeepSeek | 400 | 30,683 / 52,256 | 21 | **0 / 21** | 112.9s | $18.44 |
| GLM | 400 | 14,371 / 76,914 | 36 | **0 / 36** | 69.6s | $6.97 |
| Kimi | 400 | 12,643 / 18,919 | 0 | 0 / 0 | 90.3s | $57.05 |

- **57 of 1,200 calls (4.8%) hit `128k/131k` token ceilings and produced 0/57 valid submissions**, yet stretched the slowest run (`ahc010 I3_G3`) to >2 hours while 23 other runs finished in ~45 minutes. Unifying `max_tokens = 65536` across all three models keeps 95-100% of valid completions while cutting runaway loop cost and latency in half.
- **Zero HTTP 429 rate limits occurred across >1,200 requests**, meaning the old `or_caps["glm"] = 12` cap and `0.40s` stagger artificially slowed runs 2-3x.
- **Stalled SSE streams waited up to 20 minutes (`timeout_s = 1200`)** before retrying; adding a 180s token-stall watchdog and 480s total cap removes tail hangs.

## 4. Next-step verification plan (budget-gated within remaining ~$910 balance)

1. **Step A — Fixed-board A/B check (`~$38`, 10 runs, ~20 min):** Re-run only the 2 `DKG` rooms (`DKG` + `DKG_REP1`) on the same 5 ALE-Bench tasks using the new unified shared-prefix full-top-3 board (all 3 solutions visible, full 1,200-char notes, full collaboration instructions, shared KV prefix, uniform `max_tokens=65536`). Compare directly against `C2 = 2447.0` (isolated 27-triplet) and old `compact` `C4 = 2309.0`.
   - **Go criterion:** Fixed-board `DKG` restores `~2700+` Elo and clearly beats `C2` (`>= +150-200` Elo).
   - **Stop / pivot criterion:** If full-top-3 `DKG` still fails to beat `C2` on these 5 tasks, stop large-scale ALE runs and inspect whether OpenRouter checkpoints drifted or whether `3×16` needs an explicit anti-overfitting / diversity mechanism.
2. **Step B — Complete 8-task 9-agent causal matrix (`~$190-210` incremental):** If Step A passes, complete `decomp_full` on all 8 ALE-Bench tasks (`T0`, `T1`, `T2` = 9 agents per task) to report exact 48-call `C1..C4` (`DiD`) and exact 144-call `P0/P1/P2` (`P2 - P1`).
3. **Step C — Single-family substitution (`~$200`) and AlphaEvolve-16 transfer (`~$280`):** Only after Step B establishes the communication vs. selection split, run single-family Prompt (`explore/optimize/audit`) and Temperature (`0.1/0.4/0.9`) arms on ALE-Bench-8, then replicate on AlphaEvolve-16.

## 5. Step A A/B check (`shared_full` top-3 board, `$33.75` spent, `$875.27` remaining)

Re-ran the 2 `DKG` rooms on the same 5 ALE-Bench tasks under the fixed `shared_full` board (`7/10` runs completed to R16; `3/10` evaluated at their R7/R10/R13 checkpoints after Switchpoint Kimi decode slowed to 4-18 tok/s on 80-90 KB prompts):

| Task | `C2` (`T0` no-comm) | Old `compact` `DKG` | New `shared_full` `DKG` / `REP1` | `shared_full` mean | `shared_full - C2` | Historical `full` `DKG` |
|---|---:|---:|---|---:|---:|---:|
| `ahc002` | 2561.4 | 2826.0 | 2733 (R16) / 2613 (R16) | 2673.0 | **+111.6** | 2733 |
| `ahc006` | 3140.4 | 3045.0 | 2783 (R16) / 2996 (R16) | 2889.5 | -250.9 | 3486 |
| `ahc009` | 3431.2 | 3175.0 | **3482** (R16) / **3482** (R16) | **3482.0** | **+50.8** | 3482 |
| `ahc010` | 695.4 | 49.0 | -110 (R10) / 252 (R16) | 71.0 | -624.4 | 1211 |
| `ahc004` | 2406.4 | 2450.0 | **2831** (R07) / 2613 (R13) | **2722.0** | **+315.6** | 2873 |
| **Mean** | **2447.0** | **2309.0** | — | **2367.5** | **-79.5** | **2757.0** |

**Outcome — Stop/Pivot Gate Triggered:**
- `shared_full` fully restored peer communication (`73-90%` note rate, `29-60%` explicit cross-family citations) and beat `C2` on 3/5 tasks (`ahc002`, `ahc009`, `ahc004`: `+112`, `+51`, `+316` Elo; `+56.7` Elo across the 4 non-`ahc010` tasks).
- However, overall mean (`2367.5`) still trailed no-communication `C2` (`2447.0`, `-79.5` Elo), proving that the gap was **not** solely caused by `compact` truncation:
  1. **Shared-board convergence & 5-seed overfitting:** Every completed `shared_full` run converged all 3 agents to identical Elo (`[2733,2733,2733]`, `[2783,2783,2783]`, `[2996,2996,2996]`, `[3482,3482,3482]`, `[252,252,252]`), losing independent branch diversity on `ahc006` and overfitting the 5 public seeds on `ahc010` (all 4 fresh shared-board runs collapsed to `-110..252` Elo vs. `C2 = 695.4`).
  2. **High single-seed variance in ALE-Bench `3×16`:** Across fresh replicates, `DKG` varied by 300-600+ Elo per task.
- **Implication:** Do not spend the remaining `$875` expanding unconstrained 16-round shared-board runs on 5-seed ALE-Bench. Pivot either to (a) **AlphaEvolve-16** (deterministic exact verifiers without 5-seed dev overfitting) or (b) **intermittent / island communication** (e.g., sync every 4 rounds or keep independent exploration branches to prevent premature monoculture).

[Structured POC JSON](poc_summary.json) · [Step A JSON](step_a_shared_full.json)
