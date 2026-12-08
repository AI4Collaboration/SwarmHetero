# SwarmHetero V2 Plain-English Guide

A 2-minute decoder for the experimental design, condition IDs, metrics, and benchmarks in **SwarmHetero V2** (pure unstructured self-organizing swarming across progressive model-weight heterogeneity).

---

## 1. Core Experimental Principle

Unlike predefined-organization multi-agent systems (assigned roles, fixed hierarchies, or scripted debate workflows), **SwarmHetero V2 tests pure self-organizing swarming**:

- Every agent receives the **exact same neutral system prompt** and enters an **anonymized shared blackboard room** (`Agent 0 .. Agent N-1`).
- **Model identities are hidden** from all agents.
- **Zero roles, zero workflow templates, zero action-taxonomy nudges.** Agents freely decide whether to explore a new algorithm, fork or hybridize a peer's verified code, critique flaws, or coordinate via natural-language room notes.
- **Uniform high reasoning effort:** All 4 open-weight model families run at identical `reasoning={"effort": "high"}`, `temperature=0.4`, and native maximum completion tokens (`128,000` for DeepSeek/Kimi/GLM; `32,768` for Nemotron).
- **Zero random seeds:** All statistical power comes from paired cross-domain breadth across **100 strictly open-ended, non-saturated tasks** spanning 4 mainstream 2025 benchmarks.

---

## 2. The 4 Open-Weight Model Families

| Short Code | Model Family | OpenRouter Model ID | Reasoning Effort |
|:---:|---|---|---|
| `D` | DeepSeek | `deepseek/deepseek-v4.1-flash-1017` | `high` |
| `K` | Kimi | `moonshotai/kimi-k3.1-pro` | `high` |
| `G` | GLM | `z-ai/glm-5.3-flash` | `high` |
| `N` | Nemotron | `nvidia/nemotron-3-ultra-550b-a55b` | `high` |

---

## 3. Condition ID Decoder (Exact `1/4 D + 1/4 K + 1/4 G + 1/4 N` Marginal Balance)

Every heterogeneity level `K ∈ {1, 2, 3, 4}` uses an **exact 25% marginal share** of each of the 4 model families so stronger models never skew level averages:

### Progressive Heterogeneity at `N = 4` Agents × 3 Rounds (`12` LLM calls / run)

| Level | Shannon Entropy | Condition IDs (`--suite swarm11`) | Roster Composition |
|---|---:|---|---|
| **`K = 1` (Homogeneous)** | `0.00 bits` | `S4_K1_DDDD`, `S4_K1_KKKK`, `S4_K1_GGGG`, `S4_K1_NNNN` | 4 identical copies of 1 family |
| **`K = 2` (2 Families)** | `1.00 bits` | `S4_K2_DDKK`, `S4_K2_GGNN` | 2 + 2 balanced pairs |
| **`K = 3` (3 Families)** | `1.50 bits` | `S4_K3_DDKG`, `S4_K3_KKGN`, `S4_K3_GGND`, `S4_K3_NNDK` | Cyclic 2 + 1 + 1 balanced quartets |
| **`K = 4` (Full Hetero)** | `2.00 bits` | `S4_K4_DKGN` | 1 DeepSeek + 1 Kimi + 1 GLM + 1 Nemotron |

*No-Board Independent Best-of-N Controls (ADRS fast benchmark):* `I4_K1_{DDDD,KKKK,GGGG,NNNN}` and `I4_K4_DKGN` run the exact same `4 × 3 = 12` call budget with peer room communication removed, isolating the interaction between heterogeneity and open communication.

### Swarm-Size Scaling at `N = 16` Agents × 3 Rounds (`48` LLM calls / run)

| Level | Condition IDs (`--suite n16`) | Roster Composition |
|---|---|---|
| **`N = 16` Homogeneous (`K = 1`)** | `S16_K1_D16`, `S16_K1_K16`, `S16_K1_G16`, `S16_K1_N16` | 16 copies of 1 family |
| **`N = 16` Heterogeneous (`K = 4`)** | `S16_K4_DKGN4` | 4 DeepSeek + 4 Kimi + 4 GLM + 4 Nemotron |

---

## 4. Metrics & Emergent Self-Organization Telemetry

All structural metrics are measured **purely post-hoc** without instructing or nudging agents:

1. **Within-Task Standardized z-Score:** For every task, scores across the 11 `swarm11` conditions are z-scored (`(x - μ) / σ`) separately on Primary (dev/test) and Sealed/OOD splits so all 4 heterogeneous benchmarks aggregate cleanly on a shared dimensionless scale. Paired comparisons use two-sided Wilcoxon signed-rank tests and 5,000-resample paired bootstrap 95% CIs.
2. **Realized Effective Channels (`K*_AST,valid`):** Label-free von Neumann entropy effective rank \(K^* = 2^{H(\rho)}\) (Yang et al., 2026, [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)) computed over cosine-similarity matrices of normalized AST/token code representations across valid submissions, tracked both overall and round-by-round (`R1 → R2 → R3`) to diagnose **herding collapse vs. sustained exploration**.
3. **Objective AST Code Forking & Hybridization (`R2+`):**
   - **AST Fork Peer %:** Fraction of Round 2–3 valid submissions whose nearest prior-round AST neighbor was authored by a *different agent*.
   - **AST Cross-Family Fork %:** Fraction of Round 2–3 valid submissions whose nearest prior-round AST neighbor was authored by a *different model family* (despite hidden model identities).
   - **AST Hybrid %:** Fraction of Round 2–3 valid submissions combining distinct AST subtrees/motifs from `>= 2` prior-round agents.
   - **Champion Cross-Family Lineage %:** Fraction of winning solutions whose nearest prior-round AST parent was written by a different model family.

---

## 5. Benchmarks & Verified Citations (100 Open-Ended Tasks)

| Benchmark | Venue & Citation | Tasks | Verifier & Sealed/OOD Split |
|---|---|---:|---|
| **ADRS Systems** | UC Berkeley SkyLab (2025), [arXiv:2512.14806](https://arxiv.org/abs/2512.14806) | **4** | Real AWS Spot traces (`cant_be_late`), multi-cloud broadcast (`cloudcast`), KV-cache SQL reordering (`llm_sql`), DB transaction scheduling (`txn_scheduling`); dev → sealed unseen workloads/traces. |
| **AlphaEvolve Maths** | Google DeepMind (2025), [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | **16** | Exact Python/SciPy mathematical construction verifiers (circle/hexagon packings, Heilbronn, autocorrelations, Erdos overlap, kissing number 9D, cap sets, etc.); dev `n` → sealed larger OOD `n` + fresh seed. |
| **AlgoTune** | NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887) | **55** | Single-CPU-core pinned Python/NumPy/SciPy/Numba/`-O3` Cython speedup vs. reference `solve` with exact `is_solution` checks; dev → sealed test → 2× larger OOD inputs. |
| **ALE-Bench** | NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050) | **25** | C++20 (`g++ -O2`) on official AtCoder Heuristic Contest tasks with native Rust judges; 5 public seeds → 100–300 sealed `private_lite` seeds scored by exact AtCoder Human Elo Performance. |

*(Legacy V1 predefined-org & SRBench traces are preserved separately on the [`v1-traces`](https://github.com/AI4Collaboration/SwarmHetero/tree/v1-traces) branch as a standalone archive.)*
