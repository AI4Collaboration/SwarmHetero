# SwarmHetero `v1.0` Technical Reference & Condition Decoder

A concise guide to the experimental design, condition IDs, metrics, environment architecture, and benchmarks in **SwarmHetero `v1.0`** (pure self-organizing heterogeneous swarming across equal-strength open-weight LLM families).

---

## 1. Core Experimental Principle

Unlike predefined-organization multi-agent systems (assigned roles, fixed hierarchies, or scripted debate phases), **SwarmHetero tests pure self-organizing swarming**:

- Every agent receives the **exact same neutral system prompt** and enters an **anonymized shared blackboard room** (`Agent 0 .. Agent N-1`).
- **Model identities are hidden** from all agents.
- **Zero roles, zero workflow scripts, zero action-taxonomy nudges.** Agents freely choose whether to explore a fresh approach, fork or hybridize a peer's verified solution, debug a failure, or post coordination notes.
- **Uniform high reasoning effort:** All 3 equal-strength open-weight families run at identical `reasoning={"effort": "high"}`, `temperature=0.4`, and native maximum completion tokens (`131,072` DeepSeek / `65,536` Kimi / `128,000` GLM).
- **Zero random seeds:** All statistical power comes from paired cross-domain breadth across **100 strictly open-ended, non-saturated 2025 tasks** spanning 4 orthogonal benchmarks.

---

## 2. Frontier Open-Weight Families (Equal-Strength V3 Roster)

| Short Code | Model Family | OpenRouter Model ID | Reasoning Effort | Max Tokens |
|:---:|---|---|---|---:|
| `D` | DeepSeek | `deepseek/deepseek-v4.1-flash-1017` | `high` | 131,072 |
| `K` | Kimi | `moonshotai/kimi-k3.1-pro` | `high` | 65,536 |
| `G` | GLM | `z-ai/glm-5.3-flash` | `high` | 128,000 |

*(Legacy V2 4-family archive in `results/*_{swarm,n16}/` also includes `N` = `nvidia/nemotron-3-ultra-550b-a55b`.)*

---

## 3. Condition ID Decoder (Exact `1/3 D + 1/3 K + 1/3 G` Marginal Balance)

### 3.1 Progressive Heterogeneity at `N = 3 × 4` Rounds (`12` Calls / Run, `100` Tasks)

| Level | Shannon Entropy | Condition IDs (`--suite v3_n3`) | Roster Composition |
|---|---:|---|---|
| **`K = 1` (Homogeneous)** | `0.00 bits` | `V3_N3_K1_DDD`, `V3_N3_K1_KKK`, `V3_N3_K1_GGG` | 3 identical copies of 1 family |
| **`K = 2` (2 Families)** | `0.92 bits` | `V3_N3_K2_DDK`, `V3_N3_K2_KKG`, `V3_N3_K2_GGD` | Cyclic 2 + 1 balanced triplets |
| **`K = 3` (Full Hetero)** | `1.58 bits` | `V3_N3_K3_DKG` | 1 DeepSeek + 1 Kimi + 1 GLM |

### 3.2 Multi-Point Swarm-Size Scaling (`R = 4` Rounds, `N = 3 → 6 → 12 → 18`)

- `--suite v3_n6` (`24` calls): `V3_N6_K1_{D6,K6,G6}` vs. `V3_N6_K3_DKG2`
- `--suite v3_n12` (`48` calls): `V3_N12_K1_{D12,K12,G12}` vs. `V3_N12_K3_DKG4`
- `--suite v3_n18` (`72` calls): `V3_N18_K1_{D18,K18,G18}` vs. `V3_N18_K3_DKG6`

### 3.3 Iso-Budget `B = N × R = 48` Factor Spectrum & Causal `2×2` Control (`40` Scaling Tasks)

| Suite Flag | Topology (`N × R = 48`) | Mode | Condition IDs |
|---|---|---|---|
| `v3_n48_r1` | `N = 48 × R = 1` (Pure Width) | Independent | `V3_N48R1_K1_{D48,K48,G48}`, `V3_N48R1_K3_DKG16` |
| `v3_n24_r2` | `N = 24 × R = 2` (2-Round Swarm) | Blackboard | `V3_N24R2_K1_{D24,K24,G24}`, `V3_N24R2_K3_DKG8` |
| `v3_i12_r4` | `I = 12 × R = 4` (Causal Control) | Independent | `V3_I12_K1_{D12,K12,G12}`, `V3_I12_K3_DKG4` |
| `v3_n12` | `N = 12 × R = 4` (Wide Swarm) | Blackboard | `V3_N12_K1_{D12,K12,G12}`, `V3_N12_K3_DKG4` |
| `v3_n6_r8` | `N = 6 × R = 8` (Balanced Swarm) | Blackboard | `V3_N6R8_K1_{D6,K6,G6}`, `V3_N6R8_K3_DKG2` |
| `v3_n3_r16` | `N = 3 × R = 16` (Deep `N=K` Swarm) | Blackboard | `V3_N3R16_K1_{D3,K3,G3}`, `V3_N3R16_K3_DKG` |
| `v3_s1_r48` | `N = 1 × R = 48` (Serial / Relay) | Indep / Relay | `V3_S1R48_K1_{D,K,G}`, `V3_S1R48_K3_ROT` (`D→K→G` rotating) |

---

## 4. Metrics & Post-Hoc Emergent Telemetry

1. **0–100 Within-Task Normalized Sealed/OOD Score:** Scales each task linearly from worst=0 to best=100 across the compared conditions so all 4 orthogonal domains combine cleanly alongside native speedups, Elo ratings, paired two-sided Wilcoxon `p`-values, and 5,000-resample bootstrap 95% CIs.
2. **Realized Effective Channels (`K*_valid`):** Label-free von Neumann entropy effective rank \(K^* = 2^{H(\rho)}\) (Yang et al., 2026, [arXiv:2602.03794](https://arxiv.org/abs/2602.03794)) over TF-IDF cosine similarity matrices of single-pass AST + Cython/C++20 features across valid submissions, tracked round-by-round (`R1 → R_max`).
3. **Objective AST Forking & Cross-Family Lineage:** Measures the fraction of `R2+` valid submissions whose nearest prior-round AST neighbor (`cosine >= 0.65`) belongs to a peer or a *different* model family (despite hidden labels), plus champion cross-family AST lineage.

---

## 5. Benchmarks & Verified Citations (100 Open-Ended Tasks)

| Benchmark | Venue & Citation | Tasks | Verifier & Sealed/OOD Split |
|---|---|---:|---|
| **ADRS Systems** | UC Berkeley SkyLab (2025), [arXiv:2512.14806](https://arxiv.org/abs/2512.14806) | **4** | Real AWS Spot traces (`cant_be_late`), multi-cloud broadcast (`cloudcast`), KV-cache SQL reordering (`llm_sql`), DB transaction scheduling (`txn_scheduling`); dev → sealed unseen workloads/traces. |
| **AlphaEvolve Maths** | Google DeepMind (2025), [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | **16** | Exact Python/SciPy mathematical construction verifiers (circle/hexagon packings, Heilbronn, autocorrelations, Erdos overlap, kissing 9D, cap sets, girth-5); dev `n` → sealed larger OOD `n` + fresh seed. |
| **AlgoTune** | NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887) | **55** | Single-CPU-core pinned Python/NumPy/SciPy/Numba/`-O3` C++17 Cython speedup vs. reference `solve` with exact `is_solution` checks; dev → sealed test → 2× larger OOD inputs. |
| **ALE-Bench** | NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050) | **25** | C++20 (`g++ -O2`) on official AtCoder Heuristic Contest tasks with native Rust judges; 5 public seeds → 100–300 sealed `private_lite` seeds scored by official AtCoder Human Elo Performance. |

*(Legacy V1 predefined-org & SRBench archive: [`v1-traces`](https://github.com/AI4Collaboration/SwarmHetero/tree/v1-traces) branch.)*

---

## 6. Three-Axis Heterogeneity Decomposition & Planned Controls (`TBD`)

Decomposing agent $i$'s round-$r$ policy as $\pi_i(y \mid x, h_r) = p_{\theta_i}(y \mid s_i, x, h_r; \phi_i)$ separates **weight** ($\theta_i$), **prompt prefix** ($s_i$), and **decoding** ($\phi_i$) heterogeneity:

- **Why Pinned Open-Weight Models:** Closed commercial reasoning APIs frequently lock/override decoding parameters ($\phi$), inject hidden vendor system prompts ($s$), and apply opaque adaptive thinking budgets—confounding $\theta$ with unobservable $s/\phi$ shifts. Pinned open-weight models (`D`, `K`, `G`) enable strict *ceteris paribus* control on the primary weight axis ($L2$, equal-strength cross-family) AND exact decoding-heterogeneity ablations on identical checkpoints.
- **Targeted `N=3 × R=16` Three-Axis Suites (ready in `config.py` / `scripts/run.py`, quantitative runs `TBD`):**
  - `--suite v3_n3r16_decode`: Decoding heterogeneity ($T_i \in \{0.1, 0.4, 0.9\}$) on homogeneous $K_w=1$ rosters vs. marginally balanced fixed-$T$ controls ($T=0.1, 0.9$, complementing existing $T=0.4$ in `v3_n3_r16`).
  - `--suite v3_n3r16_prompt_p1`: Marginally balanced $2 \times 2$ weight $\times$ non-spoiler epistemic-posture P1 prompts ($K_w \in \{1, 3\} \times K_p \in \{1, 3\}$ over `explore` / `optimize` / `audit`; excludes role/workflow P2 scripts and task-hint P3 prompts).
- **Remaining Wave 2 `B=48` Boundary Completion (`TBD`):** Finish `v3_n48_r1`, `v3_n24_r2`, `v3_s1_r48`, and the 6 remaining AlphaEvolve `v3_i12_r4` tasks across all 40 scaling tasks.
