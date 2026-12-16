# Offline Selection vs. Communication Decomposition (Zero API Calls)

This report audits actual peer communication in archived V3 trajectories and separates
pure solution-pool selection diversity from cross-family iterative refinement using
stored runs and local held-out OOD evaluations (`per_agent_ood_eval.json`).

## 1. Did blackboard agents actually communicate?

Yes. Across all 40 `N=3 × R=16` and 40 `N=12 × R=4` mixed-family (`DKG`) blackboard runs,
there were **0 silent runs**. Peer mentions drop to **0.0%** in the independent `I12_R4` control.

| Suite (`K=3` runs) | Mode | Note rate | Mean words | R2+ cross-family `Agent X` ref | R2+ cross-family AST match | Silent runs |
|---|---|---:|---:|---:|---:|---:|
| `n3r16_ae` | blackboard | 84.9% | 155.3 | 31.0% | 41.7% | 0/16 |
| `n3r16_ale` | blackboard | 79.2% | 148.5 | 43.3% | 42.1% | 0/8 |
| `n3r16_at` | blackboard | 96.5% | 169.1 | 62.0% | 58.4% | 0/12 |
| `n3r16_adrs` | blackboard | 91.1% | 158.9 | 41.7% | 33.8% | 0/4 |
| `n12_ae` | blackboard | 77.1% | 139.9 | 22.6% | 46.6% | 0/16 |
| `n12_ale` | blackboard | 66.4% | 131.1 | 27.8% | 52.3% | 0/8 |
| `n12_at` | blackboard | 92.7% | 158.0 | 44.7% | 51.1% | 0/12 |
| `n12_adrs` | blackboard | 90.6% | 149.7 | 26.4% | 54.7% | 0/4 |
| `i12_ae` | independent | 29.6% | 219.4 | 0.0% | 4.5% | 0/5 |
| `i12_ale` | independent | 25.8% | 210.8 | 0.0% | 1.9% | 0/8 |
| `i12_at` | independent | 34.9% | 212.3 | 0.0% | 13.2% | 0/12 |
| `i12_adrs` | independent | 33.3% | 212.9 | 0.0% | 3.6% | 0/4 |

- **Multi-hop AST ancestor lineage (`cosine >= 0.65`):** In paired `12×4` controls (`n=29`), no-board false positives are **2/29 (6.9%)** (0/5 AlphaEvolve, 0/8 ALE-Bench), rising to **23/29 (79.3%)** with a shared board. At `3×16`, **35/40 (87.5%)** `DKG` champions trace through at least two families (mean OOD gap **+21.8 pts**, 23W-11L vs. **+2.8 pts** on the 5 single-family lineages).
- **Per-family note habits in `3×16` `DKG`:** GLM (90.6% notes, 233.7 words, 73.2% explicit refs), DeepSeek (74.2%, 212.5 words, 53.3%), Kimi (98.8%, 54.8 words, 5.0% terse math notes).

## 2. Ceiling-breaking (`DKG > max`) vs. floor-lifting (`mean < DKG <= max`)

| Suite | Tasks | `DKG > mean` | `DKG > max(D,K,G)` | 4-team gap = up-to-max + above-max | `DKG` author != strongest solo family | `DKG >` author's own `F3` |
|---|---:|---:|---:|---|---:|---:|
| `N48_R1_nocomm` | 13 | 10/13 (76.9%) | 3/13 (23.1%) | +20.2 = +9.2 + +11.0 | 5/9 (55.6%) | 6/13 (46.2%) |
| `I12_R4_nocomm_audited` | 28 | 16/28 (57.1%) | 6/28 (21.4%) | +8.7 = +5.0 + +3.7 | 7/16 (43.8%) | 12/28 (42.9%) |
| `N3_R4_shallow_orig` | 100 | 58/100 (58.0%) | 26/100 (26.0%) | +15.3 = +6.3 + +9.0 | 34/54 (63.0%) | 48/100 (48.0%) |
| `N12_R4_wide_audited` | 40 | 25/40 (62.5%) | 14/40 (35.0%) | +20.1 = +9.3 + +10.9 | 9/24 (37.5%) | 22/40 (55.0%) |
| `N6_R8_balanced_audited` | 40 | 19/40 (47.5%) | 9/40 (22.5%) | +1.6 = -7.5 + +9.1 | 13/18 (72.2%) | 19/40 (47.5%) |
| `N3_R16_deep_audited` | 40 | 26/40 (65.0%) | 10/40 (25.0%) | +19.4 = +10.9 + +8.6 | 19/24 (79.2%) | 24/40 (60.0%) |

## 3. Zero-communication portfolio selection (exact virtual regrouping)

- **AlphaEvolve `N3_R16` Round 1 (16 tasks, zero comm, exact 64 DKG vs. 12 homo triplets on held-out OOD):** `86.4` vs. `82.9` (**+3.52 pts**, 11W-5L, `p = 0.05066`).
- **`v3_n3` Round 1 (99 complete tasks, zero comm, exact 343 vs. 105 triplets on dev):** `67.1` vs. `64.4` (**+2.73 pts**, 59W-35L, `p = 0.000147`).
- **Exact 72-call iso-budget at shallow `R=4` (`N=18`, 20 tasks: ADRS-4 + AlphaEvolve-16):** `N18 Homo = 44.8`, `Siloed Pool 3×N6 (zero cross-family comm) = 57.6` (+12.8 pts, 13W-6L), `N18 Hetero Shared = 60.0` (+2.4 pts above the siloed pool). At shallow `R=4`, portfolio diversity captures most of the gain; the larger communication breakout appears at deeper `3×16` (starting at Round 5).

## 4. Per-family held-out OOD lift inside `3×16` `DKG` (24 primary tasks)

Comparing each individual family's own best dev submission inside `DKG` (16 calls of that family)
against its own 3-agent homogeneous room winner `F3` (48 calls of that family) removes final multi-family selection:

- **ALE-Bench (`n=8`, native private Elo):** Every single family improves over its own 48-call `F3` room: DeepSeek **+550.9 Elo** (7W-0L-1T, `p = 0.01562`), Kimi **+345.5 Elo** (5W-2L-1T), GLM **+499.4 Elo** (5W-1L-2T). Average individual `DKG` agent = **2844.9 Elo** vs. `F3` winners **2379.6 Elo** (**+465.2 Elo**, 7W-1L, `p = 0.01562`), and 4/8 tasks strictly beat all three `F3` rooms (`max(D3, K3, G3)`).
- **AlphaEvolve (`n=16`, 12-agent OOD 0-100):** DeepSeek **+24.3** and GLM **+18.6** lift strongly inside `DKG`, while Kimi is **-2.7** (acting mainly as an idea donor). Dev-winner OOD failures drop from **4/48 (8.3%)** in `F3` to **0/16** in `DKG`, and 3/16 tasks strictly beat all three `F3` rooms.
- **Pooled 24 primary tasks (0-100 OOD):** Total `DKG` winner vs. `F3` winner = **+31.7 pts** (18W-4L-2T, `p = 3.34e-05`), of which **+26.2 pts (82.9%)** already appears in the average individual `DKG` agent (`p = 0.00297`), with **+5.4 pts** (`p = 0.181`) from within-`DKG` selection.

## 5. Methodological note on regrouping communicating rooms (compute leakage)

Inside `N=3 × R=16` single-family boards (`F3`), peers converge tightly: `room_max - avg_agent` has median **0.40 pts** (mean 4.62) on dev and **2.83 pts** (mean 11.60) on AlphaEvolve OOD, versus median **13.53 pts** (mean 16.58) across 3 independent agents in `I12_R4`. Consequently, pulling one agent from each of `D3`, `K3`, and `G3` does not form a 48-call control (it leaks 144 calls of search). Clean 9-agent (`3D+3K+3G`) decomposition requires regrouping from isolated `T0` at 48 calls (`C2 - C1`) and comparing full 9-agent pools (`P2` vs. `P1` vs. `P0`) at 144 calls.

[Structured JSON](offline_decomposition.json) · [Per-agent OOD cache](per_agent_ood_eval.json)
