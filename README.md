# SwarmHetero

Self-organizing model heterogeneity (`K = 1 → 3`) and optimal `(N, R)` scaling in open-weight LLM swarms (`1,695` verified V3 runs · `54,240` high-reasoning calls · `100` open-ended 2025 tasks).

## Settings

- **Three-Axis Scope & Why Open-Weight:** Decomposing agent $i$'s round-$r$ policy as $\pi_i(y \mid x, h_r) = p_{\theta_i}(y \mid s_i, x, h_r; \phi_i)$, we isolate **weight (model-family) heterogeneity** ($K_w \in \{1, 2, 3\}$) across `3` equal-strength pinned open-weight families at uniform `reasoning={"effort": "high"}`, `T = 0.4` — `DeepSeek-V4.1-Flash` (`D`), `Kimi-K3.1-Pro` (`K`), `GLM-5.3-Flash` (`G`) — with exact `1/3` marginal family balance at every $K_w$, scale $N$, and iso-budget factorization $B = N \times R = 48$. Pinned open-weight models allow strict *ceteris paribus* alignment without opaque closed-API decoding overrides or hidden system prompts. Homogeneous controls run $K_w = 1$ ($N$ identical copies averaged `1/3` per family) alongside no-board isolated baselines (`I12×R4`, `N48×R1`).
- **Intra-Swarm Coordination & Inter-Swarm Isolation:** All `N` agents share the exact same neutral prompt (`Agent 0 .. N-1`, hidden model IDs, zero assigned roles or workflow scripts) and collaborate solely through an anonymized shared blackboard showing deduplicated verified code (up to `24 KB`, top-3 distinct full solutions + Cython kernels), dev scores, short room notes, and peer `FAIL` tags. Distinct swarms run in **strict isolation** (zero cross-swarm leakage).
- **Benchmarks (`100` Open-Ended 2025 Tasks, Zero Random Seeds; full decoder in [`docs/GUIDE.md`](docs/GUIDE.md)):**
  - **ADRS Systems** (`4T`, [arXiv:2512.14806](https://arxiv.org/abs/2512.14806)): cloud spot, multi-cloud broadcast, KV-cache SQL, DB txn scheduling (dev → unseen workloads/traces).
  - **AlphaEvolve Maths** (`16T`, [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)): unsolved mathematical constructions (dev `n` → sealed larger OOD `n`).
  - **AlgoTune** (`55T`, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887); `scale12` for scaling/`B=48`): single-core pinned Python/Numba/Cython speedups (dev → sealed test → `2×` OOD).
  - **ALE-Bench** (`25T`, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050); `scale8` for scaling/`B=48`): AtCoder Heuristic Contest C++20 on native Rust judges (5 public → 100–300 private seeds, official Human Elo).
- **Metrics:** Within-task `0–100` normalized Sealed/OOD score, paired Wilcoxon `p`, 5,000-resample bootstrap 95% CI, native speedups/Elo, and post-hoc `K*_valid`, `rho_persist`, and cross-family AST lineage.

## Findings

1. **Divergent Iso-Budget `(N*, R*)` Law at `B = N × R = 48` (`40/40` Tasks = `480` Runs):** Homogeneous swarms peak at `(6, 8)` (`53.4`) and **collapse at deep rounds `(3, 16)` (`49.5`, ALE `-168 Elo`)** due to echo-chamber lock-in. Heterogeneous swarms peak at **minimal width `N* = K = 3`, maximal depth `R* = 16`** (`71.6`, **`+22.2` pts**, `p = 4.4e-5`; AlgoTune-12 **`373.7×` Test / `225.4×` OOD**; ALE-Bench-8 **`2,834` Mean / `3,089` Median Elo**).

| Topology (`N × R = 48`) | Homo `K=1` (0–100) | **Hetero `K=3` (0–100)** | `Δ` [95% CI] | `p` | AlgoTune-12 OOD (`H` vs `K=3`) | ALE-Bench-8 Elo (`H` vs `K=3`) |
|---|---:|---:|---:|---:|---|---|
| `N=12 × R=4` (Wide) | 51.7 | **61.3** | `+9.6 [-1.6, +20.6]` | `0.0253` | `35.5×` vs **`166.5×`** | `2548` vs **`2660`** |
| `N=6  × R=8` (Balanced) | **53.4** | **55.9** | `+2.5 [-9.0, +14.0]` | `0.699` | `53.2×` vs **`176.9×`** | `2505` vs `2380` *(7/8 clean `2736`)* |
| `N=3  × R=16` (Deep `N=K`) | 49.5 | **71.6** | **`+22.2 [+12.3, +31.7]`** | **`4.4e-5`** | `93.0×` vs **`225.4×`** | `2380` vs **`2834`** *(med `3089`)* |

2. **Causal `2×2` Proof (`I12×R4` No-Board vs. `N12×R4` Blackboard, `n = 28` Paired Tasks) & `R = 1 → 2` Boundary:** Free communication gives Homo no significant lift (`40.5 → 44.1`, `+3.6`, `p = 0.47`; AlgoTune OOD **`-24%`**: `46.7× → 35.5×`) but boosts Hetero by **`+21.2` pts** (`50.3 → 71.5`, `p = 0.0421`; AlgoTune OOD **`+95%`**: `85.5× → 166.5×`, DiD **`+17.7` pts**). On AlgoTune Wave 2 checkpoints, zero-chat `N=48×R=1` (`n=8`) gives zero diversity lift (`0.93×`), jumping to **`3.07×`** with 1 round of chat (`N=24×R=2`, `n=9`). *(Planned `TBD`: targeted `N=3×R=16` decoding & P1 epistemic-prompt controls `--preset three_axis` and full 40T Wave 2 completion `--preset wave2`.)*

3. **Progressive Heterogeneity (`100` Tasks, `N=3 × R=4` = `700` Runs):** Mean 0–100 Sealed/OOD rises monotonically **`43.8` (`K=1`) → `56.3` (`K=2`, `p = 3.1e-5`) → `57.1` (`K=3`, `p = 0.00062`)**. The top 3 of 7 conditions are all heterogeneous (`2K+1G: 60.2`, `2G+1D: 59.0 @ $16.90` — **`5.2×` cheaper than `3×Kimi` `$88.08 / 50.5`**, `D+K+G: 57.1`).

| Level (`N=3 × R=4`, `100T`) | **0–100 OOD** | Rank | ADRS | AlphaEvolve | AlgoTune | ALE-Bench | `K*_valid` | Cross-Fam Fork | Champ Cross-Fam |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `K=1` Homogeneous (`0.00b`) | **43.8** | 4.40 | 54.0 | 49.0 | 38.6 (`20.4×`) | 50.3 (`2013 Elo`) | 2.96 | 0.0% | 0.0% |
| `K=2` Two Families (`0.92b`) | **56.3** | 3.73 | 64.4 | **68.7** | 51.2 (`24.1×`) | 58.5 (`2132 Elo`) | 3.22 | 29.7% | 25.9% |
| `K=3` Full `D+K+G` (`1.58b`) | **57.1** | **3.63** | **70.0** | 56.8 | **54.4 (`26.9×`)** | **61.1 (`2053 Elo`)** | **3.34** | **49.6%** | **45.5%** |

4. **Swarm-Size Scaling (`N = 3 → 6 → 12 → 18`, `R = 4`):** On 40T (`N = 3 → 6 → 12`), Homo stalls (`45.6 → 60.9 → 63.6`) while Hetero widens its lead (`49.9 → 66.5 → 75.8`, `+12.2`, `p = 0.015`); on 20T ADRS + AlphaEvolve (`N = 3 → 18`), Hetero leads at every scale (`58.2 → 68.5 → 73.4 → 77.1` vs. Homo `53.8 → 63.5 → 67.0 → 72.1`).

5. **Emergent Intra-Swarm Mechanisms:** Despite hidden IDs, `49.6%` of R2–4 AST forks and `45.5%` of champions cross model families; AlgoTune `K=3` exhibits spontaneous specialization (`DeepSeek 44.3%` R1 leaders → `Kimi + GLM 70.8%` final winners) and higher `N=12` OOD/Dev retention (`1.20` Hetero vs. `0.59–0.80` Homo).

![Iso-Budget B=48 Optimality and Causal 2x2](results/v3_analysis/fig_v3_iso_optimality.png)
![Progressive Heterogeneity and Swarm-Size Scaling](results/v3_analysis/fig_v3_main.png)

## Quickstart

```bash
INSTALL_ALGOTUNE=1 bash scripts/setup_env.sh             # drop INSTALL_ALGOTUNE=1 for <4s core install
.venv/bin/python tests/test_suite.py                     # offline unit + integration + exact 100T/40T tests
.venv/bin/python -m swarm_diversity.analysis all         # reproduce all V3, Iso-Budget B=48 & forensics tables
.venv/bin/python scripts/run.py --preset three_axis --dry-run  # preview remaining runs (also: smoke | wave2 | all)
```
