# SwarmHetero experiment guide

## 1. One question, staged comparisons

**How much does mixing model families improve a self-organizing LLM swarm, and how much of that gain can one family recover by varying prompts or sampling temperatures?**

**Completed study.** The [100-task V3 comparison](../results/v3_analysis/v3_meta.json) varies the number of model families ($K_w = 1, 2, 3$) at three agents and four rounds. A separate [40-task comparison](../results/v3_analysis/v3_iso_meta.json) holds the number of calls at 48 and trades team size for rounds. The 3 × 16 configuration had the largest observed three-family versus one-family gap of the three fully matched configurations. That observation motivates the follow-up; it does not establish that 3 × 16 is universally optimal.

**Planned follow-up.** At **3 agents × 16 rounds**, the default screen uses **AlphaEvolve-16 + ALE-Bench-8**. In the historical 3 × 16 runs, the mixed team beat the mean single-family score on 11 of 16 mathematical tasks (two ties) and 7 of 8 programming contests. The paired two-sided Wilcoxon tests on the native held-out scores gave `p = 0.0245` and `p = 0.0156`, respectively. These results informed benchmark selection, so the screen targets settings with an observed family advantage. It uses new baselines and does not reuse archived scores as controls.

Both benchmarks evaluate the submitted solution directly rather than using a speedup on repeated inputs as the objective. To include AlgoTune-12 with the `fresh_v2` timer, add `--benchmarks alphaevolve alebench algotune`. The [task lists and rosters](../src/swarm_diversity/config.py) and [preset definitions](../src/swarm_diversity/plan.py) specify the exact comparison.

Run in gated stages into the same output root so earlier runs are automatically reused:

| Preset | Conditions per task | Calls on 24 tasks before retries | Gate / Purpose |
|---|---:|---:|---|
| `screen` (default preview) | 10 | 11,520 | Three single-family baselines, one mixed-family team, three varied-prompt teams and three varied-temperature teams |
| `controls_prompt` | 9 | 10,368 | Fixed-prompt controls (`D/K/G × explore/optimize/audit`); run **only** if Prompt beats Homo in `screen` |
| `controls_decode` | 6 | 6,912 | Fixed-temperature controls (`T=0.1, 0.9`, reusing `T=0.4` from `neutral`); run **only** if varied temperatures beat the single-family baseline in `screen` |
| `combined` | 3 | 3,456 | Vary both prompt and temperature (one run per family, rotated by task); run **only** if one intervention partially recovers the family gain |
| `focus` | 25 | 28,800 | Full `screen + controls_prompt + controls_decode` |
| `communication` | 8 | 9,216 | Neutral teams with and without a shared board (`v3_n3_r16` vs. `v3_i3_r16`) |
| `decomp` | 5 | 5,760 | Lightweight Gate 1 selection-vs-communication check (`T0` isolated `3D+3K+3G` + 2 `DKG` rooms; `1,920` calls on `--benchmarks alebench`) |
| `decomp_full` | 9 | 10,368 | Full 9-agent (`3D+3K+3G`) `T0 / T1 / T2` decomposition (`C1..C4` at 48 calls, `P0..P2` at 144 calls, and per-family OOD lift) |
| `three_axis` | 38 | 43,776 | Full matrix (`focus + 6 DKG prompt + 4 independent + 3 combined`) |

**Main outcome.** Compare the mixed-family neutral team to (a) single-family teams using varied prompts and (b) single-family teams using varied temperatures, averaging equally over the three possible single families. `direct_comparisons` uses the same tasks for both comparisons, and `recovery_rate` reports $\Delta_a / \Delta_{\mathrm{weight}}$ on matched tasks when $\Delta_{\mathrm{weight}} > 0$ (`null` otherwise). A nonsignificant difference does not establish equivalence. Specify a meaningful tolerance for each benchmark before making a non-inferiority claim.

**How to attribute a gain.** Compare each varied condition against its own balanced baseline on the same tasks:

- Family: one agent each from DeepSeek, Kimi and GLM vs. the average of three single-family teams, neutral prompt, temperature 0.4.
- Prompt: `explore`, `optimize`, `audit` together vs. each prefix repeated three times, crossed with every single family. These are preferences, not a scripted sequence.
- Temperature: `(0.1, 0.4, 0.9)` together vs. each fixed temperature for every single family. The neutral block supplies the 0.4 control once.

The optional family × prompt analysis crosses both factors (9 + 3 + 3 + 3 conditions). Three cyclic assignments cover all family–prompt pairs in the fully mixed cell. Agent positions rotate by task. The optional communication analysis compares the family gain with and without peer visibility. Scale and depth are historical robustness checks, not separate primary questions.

Report each benchmark separately: held-out construction score for AlphaEvolve, private Elo for ALE-Bench and, if included, log OOD speedup for AlgoTune (use the reference at 1× for invalid or slower outputs, report invalid counts). Differences in log speedup correspond to log ratios. Comparisons use complete matched task blocks, list included tasks, and mark missing contrasts `TBD`. Do not choose primary tasks based on screening scores.

### Reproducing the historical comparisons

```bash
.venv/bin/python -m swarm_diversity.analysis v3           # 100 tasks, original timings
.venv/bin/python -m swarm_diversity.analysis iso          # 48 calls, original timings
.venv/bin/python -m swarm_diversity.analysis iso_audited  # 48 calls, audited AlgoTune timings
```

`iso_audited` reads the [192 stored re-evaluations](../results/v3_analysis/algotune_fresh_v2_audit.json) and prints JSON. It checks the original validity and speedup for every matched task and condition before substituting the new test and OOD measurements. It neither runs submitted code nor changes which solution won on development data. The 192 records cover 12 AlgoTune tasks × 4 teams × 4 configurations, including the independent 12 × 4 control.

Read the results as three distinct comparisons:

- `primary_40t`: Each task has 12 scores, four teams at each of 3 × 16, 6 × 8 and 12 × 4. Within a task, scale those scores to 0–100 before averaging the three single-family scores. Compare that mean with the mixed team on the same task, then average the paired differences over 40 tasks.
- `selection_native_n3r16`: Reproduce the task lists, wins, losses, ties and paired tests behind the 24-task selection using native scores, not the 0–100 scale.
- `causal_2x2`: Compare shared versus independent teams at 12 × 4 on 28 matched tasks. The audited report omits boundary configurations without re-timed results.

## 2. Model and execution settings

| Short Code | Model Family | OpenRouter Model ID | Reasoning Effort | Max Tokens |
|:---:|---|---|---|---:|
| `D` | DeepSeek | `deepseek/deepseek-v4.1-flash-1017` | `high` | 131,072 |
| `K` | Kimi | `moonshotai/kimi-k3.1-pro` | `high` | 65,536 |
| `G` | GLM | `z-ai/glm-5.3-flash` | `high` | 128,000 |

These are requested API settings. An API identifier does not establish identical checkpoints, hidden instructions or effective reasoning budgets across providers. A rejected reasoning setting stops the launch instead of silently changing the treatment.

### Why DeepSeek, Kimi and GLM?

The [earlier four-family comparison](../results/cross_benchmark/swarm_report.md) helps explain the roster: the three retained families each led at least one benchmark. These are **four-agent, three-round team scores**, not individual model rankings. Each row below reports mean held-out scores standardized within each task across the 11 shared-board conditions. Higher is better.

| Single-family team | ADRS | AlphaEvolve | AlgoTune | ALE-Bench | All 100 tasks |
|---|---:|---:|---:|---:|---:|
| DeepSeek | −0.071 | **+0.328** | +0.080 | +0.180 | +0.139 |
| Kimi | **+0.179** | +0.310 | −0.054 | **+0.652** | +0.190 |
| GLM | −0.107 | −0.391 | **+0.244** | −0.243 | +0.007 |
| Nemotron | −0.948 | −1.628 | −1.171 | −1.192 | −1.240 |

The three retained teams had different strengths and a narrower range of overall scores. Excluding the lowest-scoring team reduces the risk that a weak baseline drives the apparent benefit of mixing. These are historical observations, not evidence that the three models are equally capable or that this is the best possible trio. The [archived values](../results/cross_benchmark/swarm_meta.json) use the original AlgoTune timer. The later `fresh_v2` audit covers V3 winners, not this earlier comparison.

We keep the V3 roster for the 24-task follow-up, including GLM even though AlgoTune is optional. In the archived 3 × 16 mixed teams, the development evaluator selected DeepSeek’s submission on 8 tasks, Kimi’s on 7 and GLM’s on 9 (see the [AlphaEvolve](../results/v3_iso_ae_n3r16/runs.jsonl.gz) and [ALE-Bench](../results/v3_iso_ale_n3r16/runs.jsonl.gz) records, `best_model` for `V3_N3R16_K3_DKG`). This counts who submitted the selected code, not who originated the idea or won on held-out data.

### What the decoding comparison measures

`decoding` in the analysis output means **temperature variation only**. Within each family, the three agents receive the same neutral instructions. The [client](../src/swarm_diversity/client.py) requests temperatures 0.1, 0.4 and 0.9 and leaves other sampling parameters unspecified. Lower temperature concentrates probability on likely tokens; higher temperature flattens the distribution. The same temperature need not produce the same diversity across models.

The relevant control is not just three agents at 0.4. For each task and family, compare the mixed-temperature team with the **mean** of three fixed teams: `(0.1, 0.1, 0.1)`, `(0.4, 0.4, 0.4)` and `(0.9, 0.9, 0.9)`. Both sides then give equal weight to each temperature. A positive difference means mixing beat the average fixed setting, not necessarily the best one. The screen alone cannot establish this contrast; `controls_decode` supplies the missing fixed teams.

Other [sampling controls](https://openrouter.ai/docs/api/reference/parameters) change different parts of the decision. `top_p` retains the most likely tokens up to a cumulative probability threshold, `top_k` caps their count, and repetition penalties change the scores of previously seen tokens. Omitted parameters use provider defaults. A separate `top_p` comparison should first verify endpoint support, hold temperature fixed and use matched fixed-`top_p` teams. It is not part of the current presets.

### Preview, run and resume

**Preview only:** Python 3.10+ is enough. To skip downloading historical traces on a server that supports partial clones, start with a sparse checkout:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/AI4Collaboration/SwarmHetero.git
cd SwarmHetero
git sparse-checkout set src scripts
python3 scripts/run.py --preset screen --dry-run
```

Run `git sparse-checkout disable` before setup, verification, historical analysis or live execution. Historical presets use local archives to skip completed work; a code-only checkout cannot report their coverage.

**Full checkout:** `bash scripts/setup_env.sh` uses `uv` to install the default AlphaEvolve/ALE-Bench study and numerical reports, then runs offline tests. The report commands write numeric outputs without a plotting dependency. Enable only the extras you need:

| Extra | Setup flag | Purpose |
|---|---|---|
| `plots` | `INSTALL_PLOTS=1` | Render report PNGs and regenerate paper figures |
| `adrs` | `INSTALL_ADRS=1` | SQL tables and Cloudcast graphs |
| `algotune` | `INSTALL_ALGOTUNE=1` | Live numerical solvers and Cython builds |

Combine flags before `bash scripts/setup_env.sh`, or install all with `uv pip install --python .venv/bin/python -e '.[all]'`. Use Linux for execution. ALE-Bench needs `g++`, Rust and Cargo. AlgoTune needs a C++ compiler and Python development headers. The separate integration suite (`.venv/bin/python tests/test_suite.py`) needs all extras and may download benchmark data.

```bash
# Previews: no key, dataset provisioning or model calls.
.venv/bin/python scripts/run.py --preset screen --tasks ae_circle_packing_square ahc002 --dry-run
.venv/bin/python scripts/run.py --preset screen --dry-run
.venv/bin/python scripts/run.py --preset controls_prompt --dry-run
.venv/bin/python scripts/run.py --preset controls_decode --dry-run
.venv/bin/python scripts/run.py --preset combined --dry-run

# Read completed comparisons, or count board characters on archived trajectories.
.venv/bin/python -m swarm_diversity.analysis three_axis --results-dir runs/r0
.venv/bin/python scripts/measure_board.py
```

To **opt in to paid inference**, supply `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE` via your environment. OpenRouter is the default (`OPENROUTER_API_KEY` is also supported there). For another endpoint, set `OPENAI_BASE_URL` and map each family with `SWARM_MODEL_DEEPSEEK`, `SWARM_MODEL_KIMI` and `SWARM_MODEL_GLM`. Only run generated code on a disposable worker with external isolation, restricted networking and no accessible secrets. The child environment allowlist and process timeouts do **not** provide a sandbox.

Add `--execute` and a cap to the **same** preview selection when ready. `--max-calls` is a hard per-launch cap on completion POST attempts including retries. `--max-usd` reserves estimated prompt and maximum response costs before each POST using the prices in `config.py` (default $2,000 if only a call cap is supplied). Missing usage or ambiguous failures can consume the reservation. It is not a billing guarantee; set provider-side limits too. `--concurrency` applies across the launch. Use `--max-output-tokens` to cap replies including reasoning; changing the cap changes the experiment.

- `compact` shares the board prefix across peers, keeps the most recent `2N` activity entries with up to 320 characters per note and deduplicates repeated updates. The top solution remains subject to the original 24,000-character per-code-block limit. Secondary listings share an 18,000-character code budget with the leader, which takes priority. Use `--context full` in a separate directory for the original view. For a local token proxy, install `tiktoken` separately and add `--encoding o200k_base` to `measure_board.py`.
- New outputs live under `runs/r0/`. Completed responses and scored rounds are checkpointed locally, excluding private reasoning text. Resume with the same options and directory. `--repeat-id 1` selects `runs/r1/` for a new independent repetition. `--results-dir PATH` overrides the root; do not reuse a directory across different protocols. Use `--merge` to consolidate pending local records without inference. Caps reset each launch.
- Historical presets `core`, `scaling`, `iso`, `wave2` and `all` skip published V3 coverage on the default first repetition, including canonical and per-core archives. `--repair` also schedules records with authentication errors or ≥25% transport failures. A custom results root or new repeat starts independently. `all` is the **historical matrix only**. `results/` is never a destination for new experiment records.
- The new AlgoTune timer warms up on a separate instance, times one solve per distinct input, then verifies that exact output. Historical speedups measured repeated inputs and may include cache hits. Do not pool the protocols.

### Offline performance checks

After updating, run `uv pip install --python .venv/bin/python -e .` to install `isal` and `msgspec`.

```bash
# No model requests, downloads, or execution of archived solutions.
.venv/bin/python scripts/bench_runtime.py --metrics --cpp 8
.venv/bin/python scripts/replay_schedule.py
```

`bench_runtime.py` uses a temporary index and a copy of one archive. It reports cold planning, a subsequent summary scan, merge and readback, and mock SSE decoding separately. `--metrics` recomputes all 32 archived ALE 3×16 runs; `--cpp 8` compiles and checks eight distinct small programs with a fresh binary cache. Compare against an existing checkout with `--source-root PATH`. Compare the summary and metric hashes before interpreting the timings. Include one-time header setup when measuring short batches.

`replay_schedule.py` reorders the same 4,608 recorded AlphaEvolve and ALE slots under fixed per-model limits (36 DeepSeek, 48 Kimi, 12 GLM). This estimates generation time only, including recorded errors as-is. It does not predict changes in provider latency, retries, cache hits, billing, or local evaluation time. `cache_hit_pct` in live launch statistics uses only prompt tokens covered by provider cache counters (`cache_observed_tokens`); absent telemetry gives `null`, not a measured zero.

- Launches reuse task preparation and share identical in-flight local checks within a task and split. Each agent still buys its own reply. AlgoTune timings and ADRS SQL runtime scores are not reused from disk between launches.
- ALE can prepare a process-local GCC header during generation. Only programs starting with `#include <bits/stdc++.h>` use it. Set `SWARM_DISABLE_PCH=1` to disable preparation.
- Fast gzip favors write speed. Set `SWARM_COMPACT_GZIP=1` for the previous level-6 writer when disk usage matters. Both produce deterministic, standard gzip files. Merging spools the uncompressed records to the temporary directory; set `TMPDIR` to a volume with sufficient space.
- Planning and analysis share one automatically rebuilt summary index outside the archives. Set `SWARM_ANALYSIS_CACHE` (or `SWARM_PLAN_CACHE` if unset) to choose its directory. `SWARM_DISABLE_DISK_CACHE=1` bypasses that disk index and the Python result cache, not prepared datasets, binaries or in-memory reuse.

---

## 3. Historical V3 condition IDs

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

### 3.3 Matched call budgets (`N × R = 48`, up to 40 tasks)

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
3. **Code similarity:** A nearest prior-round match (`cosine >= 0.65`) is a proxy for possible reuse, not proof of copying. The same metric can be nonzero without communication. `rho_persist` is the ratio of last-round to first-round valid diversity, undefined when the first round has no valid solutions.

---

## 5. Benchmarks & Verified Citations (100 Open-Ended Tasks)

| Benchmark | Venue & Citation | Tasks | Verifier & Sealed/OOD Split |
|---|---|---:|---|
| **ADRS Systems** | UC Berkeley SkyLab (2025), [arXiv:2512.14806](https://arxiv.org/abs/2512.14806) | **4** | Real AWS Spot traces (`cant_be_late`), multi-cloud broadcast (`cloudcast`), KV-cache SQL reordering (`llm_sql`), DB transaction scheduling (`txn_scheduling`); dev → sealed unseen workloads/traces. |
| **AlphaEvolve Maths** | Google DeepMind (2025), [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | **16** | Exact Python/SciPy mathematical construction verifiers (circle/hexagon packings, Heilbronn, autocorrelations, Erdos overlap, kissing 9D, cap sets, girth-5); dev `n` → sealed larger OOD `n` + fresh seed. |
| **AlgoTune** | NeurIPS 2025 D&B, [arXiv:2507.15887](https://arxiv.org/abs/2507.15887) | **55** | Single-CPU-core pinned Python/NumPy/SciPy/Numba/`-O3` C++17 Cython speedup vs. reference `solve` with `is_solution` checks; dev → sealed test → larger OOD inputs. |
| **ALE-Bench** | NeurIPS 2025 D&B, [arXiv:2506.09050](https://arxiv.org/abs/2506.09050) | **25** | C++20 (`g++ -O2`) on official AtCoder Heuristic Contest tasks with native Rust judges; 5 public seeds → 100–300 sealed `private_lite` seeds scored by official AtCoder Human Elo Performance. |

Historical analyses can be regenerated with `python -m swarm_diversity.analysis all`. Generated reports go to `runs/reports/`, leaving the published files intact.
