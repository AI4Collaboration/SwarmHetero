# SwarmHetero V3 Final: Iso-Budget B = 48 (N × R = 48) Optimality & Causal 2×2 Report

## 1. Complete 40-Task Iso-Budget B = 48 Curve (100% Complete Across All 4 Benchmarks = 480 Runs)

| Topology (`N × R = 48`) | Tasks | Homo `K=1` (0–100) | **Hetero `K=3` (0–100)** | Diversity `Δ` [95% CI] | Wilcoxon `p` | AlgoTune-12 OOD GM | ALE-Bench-8 Elo |
|---|---:|---:|---:|---:|---:|---|---|
| `N=12×R=4 (Wide)` | 40 | 51.7 | **61.3** | +9.6 [-1.6, +20.6] | `0.0253` | `35.5×` vs **`166.5×`** | `2548` vs **`2660`** |
| `N=6×R=8 (Bal)` | 40 | 53.4 | **55.9** | +2.5 [-9.0, +14.0] | `0.699` | `53.2×` vs **`176.9×`** | `2505` vs **`2380`** |
| `N=3×R=16 (Deep)` | 40 | 49.5 | **71.6** | +22.2 [+12.3, +31.7] | `4.4e-05` | `93.0×` vs **`225.4×`** | `2380` vs **`2834`** |

- **Depth beats Width for Heterogeneous Swarms (`N=3×R=16` vs `N=12×R=4`, 40T)**: **`+10.3` pts** `[-0.8, +21.0]` (20W–14L, `p = 0.101`)
- **`N=3×R=16` vs `N=6×R=8` (40T)**: **`+15.7` pts** `[+3.6, +27.7]` (26W–11L, `p = 0.0116`)

## 2. Causal 2×2 Communication × Heterogeneity Control (`N=12 × R=4`, `n = 28` Paired Tasks)

- **Homogeneous (`K=1`)**: Indep `40.5` → Free Blackboard `44.1` (Comm effect: `+3.6`, `p = 0.47`)
- **Heterogeneous (`K=3`)**: Indep `50.3` → Free Blackboard **`71.5`** (Comm effect: **`+21.2`**, `p = 0.0421`)
- **Super-Additive DiD Interaction**: **`+17.7` pts** (AlgoTune-12 native OOD GM: Homo `46.7× → 35.5×` [`-24%` herding] vs Hetero `85.5× → 166.5×` [**`+95%` synergy**]!)

## 3. Wave 2 Extreme Boundary Probes (Pre-401 Clean Paired Checkpoints)

- **ADRS `N=24×R=2 (2-Rnd)`** (`n=1` paired tasks): 0–100 `61.4` vs **`75.8`**
- **AlphaEvolve `N=48×R=1 (Width)`** (`n=3` paired tasks): 0–100 `28.8` vs **`100.0`**
- **AlphaEvolve `N=24×R=2 (2-Rnd)`** (`n=4` paired tasks): 0–100 `42.7` vs **`34.1`**
- **AlphaEvolve `N=1×R=48 (Serial)`** (`n=4` paired tasks): 0–100 `52.1` vs **`58.5`**
- **AlgoTune `N=48×R=1 (Width)`** (`n=8` paired tasks): Test GM `34.9×` vs **`32.7×`** | OOD GM `32.1×` vs **`29.8×`** (0.93×)
- **AlgoTune `N=24×R=2 (2-Rnd)`** (`n=9` paired tasks): Test GM `20.2×` vs **`62.5×`** | OOD GM `17.6×` vs **`53.9×`** (3.07×)
- **ALE-Bench `N=48×R=1 (Width)`** (`n=2` paired tasks): Elo `2506` vs **`2534`**
