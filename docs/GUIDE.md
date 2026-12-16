# SwarmHetero Experiment Guide

## 1. Research questions & staged presets

All live studies run at **3 agents × 16 rounds (48 calls/room)** on the primary 24-task pool (`AlphaEvolve-16 + ALE-Bench-8`; add `--benchmarks alphaevolve alebench algotune` to include `AlgoTune-12` under `fresh_v2` single-shot timing).

| Preset | Rooms / task | Calls on 24 tasks | Purpose / Gate |
|---|---:|---:|---|
| `decomp` (default preview) | 5 | 5,760 | Gate 1: `T0` isolated `3D+3K+3G` (`I3_D3/K3/G3`) + 2 `DKG` rooms (`1,920` calls on `alebench`) |
| `decomp_full` | 9 | 10,368 | Full 9-agent (`3D+3K+3G`) `T0 / T1 / T2` causal matrix (`C1..C4` at 48c, `P0..P2` at 144c) |
| `screen` | 10 | 11,520 | Single-family baselines, `DKG`, varied-prompt teams, and varied-temperature teams |
| `controls_prompt` | 9 | 10,368 | Fixed-prompt controls (`D/K/G × explore/optimize/audit`); run only if Prompt beats Homo |
| `controls_decode` | 6 | 6,912 | Fixed-temperature controls (`T=0.1, 0.9`; `T=0.4` reused from `neutral`) |
| `combined` | 3 | 3,456 | Combined varied prompt + temperature per family |
| `focus` | 25 | 28,800 | `screen + controls_prompt + controls_decode` |
| `communication` | 8 | 9,216 | Neutral `v3_n3_r16` vs. independent `v3_i3_r16` |
| `three_axis` | 38 | 43,776 | Full 3-axis factorial matrix |

Stages share `runs/r0/v3_three_axis_*`, so earlier completed runs are automatically reused when expanding to later stages.

## 2. Models, pricing, and unified board protocol

| Code | Family | OpenRouter Model ID | Price (in / out per M) | `max_tokens` | Reasoning |
|:---:|---|---|---:|---:|---|
| `D` | DeepSeek | `deepseek/deepseek-v4.1-flash-1017` | `$0.30 / $1.20` | 65,536 | `high` |
| `K` | Kimi | `moonshotai/kimi-k3.1-pro` | `$2.00 / $10.00` | 65,536 | `high` |
| `G` | GLM | `z-ai/glm-5.3-flash` | `$0.15 / $0.50` | 65,536 | `high` |

- **Uniform `max_tokens = 65536`:** In the 5-task ALE-Bench POC (`1,200` calls), all 57 calls hitting the old `128k/131k` ceiling produced `0/57` valid submissions while stretching tail latency past 2 hours. Unifying at `65,536` preserves 95-100% of valid completions and balances output budget across families.
- **Unified `shared_full` board (`board = shared_full_v1`):** Displays all top 3 distinct verified solutions in full (up to 24,000 chars each, no secondary-code dropping) and full 1,200-char notes, while keeping the system prompt, task header, and shared board byte-identical across peers (placing agent identity, failure feedback, and any posture at the tail) to maximize provider KV-prefix cache hits.
- **Per-agent held-out OOD (`per_agent_ood`):** `finalize()` locally evaluates each agent's own best-dev code (deduplicated by code hash and run in parallel) with zero extra LLM calls. This unlocks exact 27-triplet `C2`, 9-agent full pools `P0/P1/P2`, and single-family OOD lift via `analysis decomp`.
- **Stream reliability & concurrency:** Default OpenRouter per-model concurrency caps are `48` with AIMD backoff on HTTP 429, `480s` total request cap, and a `180s` SSE token-stall watchdog.

## 3. Setup, preview, execute, and analyze

```bash
# Stdlib-only preview (no installation or API key)
python3 scripts/run.py --preset decomp --benchmarks alebench --dry-run

# Install core environment and run offline unit tests
bash scripts/setup_env.sh
# Optional extras: INSTALL_ADRS=1 INSTALL_ALGOTUNE=1 bash scripts/setup_env.sh

# Execute with an explicit spending or call cap (uses OPENROUTER_API_KEY or DEFAULT_KEY_FILE)
.venv/bin/python scripts/run.py --preset decomp --benchmarks alebench \
  --tasks ahc002 ahc006 ahc009 ahc010 ahc004 --execute --max-usd 130 --slot-retries 2

# Analyze completed runs
.venv/bin/python -m swarm_diversity.analysis decomp --results-dir runs/r0
.venv/bin/python -m swarm_diversity.analysis three_axis --results-dir runs/r0
```

Only execute model-generated code on isolated disposable workers; `candidate_env()` strips credentials and proxies but is not a sandbox.

## 4. Benchmarks & citations

| Benchmark | Citation | Tasks | Verifier & held-out split |
|---|---|---:|---|
| **ADRS** | UC Berkeley SkyLab (2025), [arXiv:2512.14806](https://arxiv.org/abs/2512.14806) | 4 | AWS Spot traces, multi-cloud broadcast, KV-cache SQL reordering, DB txn scheduling; dev -> unseen workloads. |
| **AlphaEvolve** | Google DeepMind (2025), [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | 16 | Exact mathematical construction verifiers; dev `n` -> larger sealed `ood_n` + fresh seed. |
| **AlgoTune** | NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887) | 55 (12 focus) | Single-core pinned `fresh_v2` single-shot timing vs. reference `solve` with exact `is_solution` checks. |
| **ALE-Bench** | NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050) | 25 (8 focus) | C++20 (`g++ -O2`) on official AtCoder Heuristic Contest tasks with native Rust judges and official private Elo. |
