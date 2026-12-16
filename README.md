# SwarmHetero

**Does mixing model families improve a self-organizing LLM swarm, how much comes from cross-family refinement vs. pure selection, and can one family recover that gain via prompts or temperature?**

## Setting

- **Roster (`3 agents × 16 rounds`, 48 calls/room):** DeepSeek-V4.1-Flash (`D`), Kimi-K3.1-Pro (`K`), and GLM-5.3-Flash (`G`) at temperature `0.4`, `reasoning=high`, and uniform `max_tokens=65536`.
- **Unified `shared_full` board:** Shows all top 3 distinct verified solutions in full (up to 24,000 chars each) and full 1,200-char peer notes while keeping the system prompt, task header, and board byte-identical across peers for KV-prefix cache hits.
- **Primary benchmarks:** `AlphaEvolve-16` + `ALE-Bench-8` (optional `AlgoTune-12` under `fresh_v2` single-shot timing and `ADRS-4`).

## Gate 1 POC findings ([full report](results/poc_ale5/poc_report.md))

On the canonical 5-task ALE-Bench prefix (`ahc002`, `ahc006`, `ahc009`, `ahc010`, `ahc004`; 25 runs, 1,200 calls, `$82.46` saved-record spend, `0` HTTP 429s):

- **Pure selection without communication (`C2 - C1`, exact 27-triplet regrouping of isolated `T0`):** **+91.5 Elo** (`2447.0` vs. `2355.5`, **5W-0L**, `p = 0.0625`).
- **Protocol bug fixed:** The previous `compact` default (`code_budget = 18000`, `max_note_chars = 320`) dropped secondary solutions on **143/146 (97.9%)** of ALE-Bench rounds and **84.3%** of AlphaEvolve rounds, reducing `compact` `DKG` to `2309.0` Elo vs. `2757.0` in prior `full`-board runs.
- **Runtime optimizations applied:** Unified `shared_full` board, uniform `max_tokens=65536` (eliminating `57/1200` zero-AC `128k` runaway loops), HTTP/2 + `msgspec` fast-path serialization, per-model concurrency `48` with AIMD, `180s` SSE token-stall watchdog (`480s` cap), and parallel deduplicated `per_agent_ood` finalization.

## Next-step plan

1. **Step A (`~$38`, 10 runs):** Re-run the 2 `DKG` rooms (`DKG` + `DKG_REP1`) on the same 5 ALE-Bench tasks under `shared_full` into `runs/r1_shared` to verify recovery against `C2 = 2447.0`.
2. **Step B (`~$190-210`, gated on Step A):** Complete `decomp_full` (`T0 / T1 / T2`) on all 8 ALE-Bench tasks for 48-call `C1..C4` (`DiD`) and 144-call `P0/P1/P2` (`P2 - P1`).
3. **Step C (`~$200` + `~$280`, gated):** Run single-family Prompt and Temperature substitution on `ALE-Bench-8`, then transfer to `AlphaEvolve-16`.

## Quickstart

```bash
python3 scripts/run.py --preset decomp --benchmarks alebench --dry-run
bash scripts/setup_env.sh
.venv/bin/python -m swarm_diversity.analysis decomp --results-dir runs/r1_shared
```

See [docs/GUIDE.md](docs/GUIDE.md) for presets, pricing, and benchmark details.
