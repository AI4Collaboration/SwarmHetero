# Results Index

All verified experimental tables, reports, and statistical JSON files organized cleanly by scope (**2,072 runs / 24,864 LLM calls across 64 tasks and 3 benchmarks**).

## 1. Unified Cross-Benchmark Meta-Analysis (`N = 64` Tasks)
Folder: [`cross_benchmark/`](cross_benchmark/)
- [`axisA_vs_axisB_report.md`](cross_benchmark/axisA_vs_axisB_report.md) — Direct head-to-head comparison of **3-Family Weights Heterogeneity vs. the 6-Rung Prompting-to-Harness Ladder** (`1/3 D + 1/3 K + 1/3 G` exact balance) + per-backbone sensitivity table.
- [`axisA_vs_axisB_meta.json`](cross_benchmark/axisA_vs_axisB_meta.json) & [`table_axisA_vs_axisB_rungs.csv`](cross_benchmark/table_axisA_vs_axisB_rungs.csv) — Machine-readable bootstrap CIs, Wilcoxon p-values, and rung summaries.
- [`cross_benchmark_report.md`](cross_benchmark/cross_benchmark_report.md) — 16-condition core matrix across all 64 tasks (Weights ladder + Persona vs. Skills + Collaboration mechanisms + Mechanistic `K*` correlations).
- [`cross_benchmark_meta.json`](cross_benchmark/cross_benchmark_meta.json) & [`table_cross_benchmark_conditions.csv`](cross_benchmark/table_cross_benchmark_conditions.csv) — Machine-readable pooled stats.

## 2. Benchmark 1 — AlgoTune (30 Tasks, 11 Scientific/CS Domains)
Folder: [`algotune/`](algotune/)
- [`paper_results_summary.md`](algotune/paper_results_summary.md) & [`table1_scale30_summary.csv`](algotune/table1_scale30_summary.csv) — Main 30-task × 16-condition results (Test & Larger-Scale OOD HM/GM).
- [`prompt_div_report.md`](algotune/prompt_div_report.md) — Axis B 6-rung Prompting-to-Harness sweep across all 30 tasks (330 new runs).
- [`mechanism_report.md`](algotune/mechanism_report.md) — Complete 45-condition × 10-task 6-mechanism & sequential role-pipeline deep-dive (450 runs).
- [`boundary_gate_report.md`](algotune/boundary_gate_report.md) — Multi-size dev boundary gate ablation eliminating dev→test over-optimization crashes (`3.13x → 6.50x`).

## 3. Benchmark 2 — SRBench + LLM-SR (24 Scientific Equation Discovery Tasks)
Folder: [`srbench_llmsr/`](srbench_llmsr/)
- [`srbench_report.md`](srbench_llmsr/srbench_report.md) & [`summary_srbench.csv`](srbench_llmsr/summary_srbench.csv) — 24-task × 16-condition core matrix (Sealed ID & Extrapolation OOD Skill / R²).
- [`prompt_div_report.md`](srbench_llmsr/prompt_div_report.md) — Axis B 6-rung Prompting-to-Harness sweep across all 24 tasks (288 new runs).

## 4. Benchmark 3 — Official ALE-Bench LITE (10 NP-Hard Heuristic Contests, C++20)
Folder: [`alebench_lite/`](alebench_lite/)
- [`alebench_report.md`](alebench_lite/alebench_report.md) & [`summary_alebench_lite10.csv`](alebench_lite/summary_alebench_lite10.csv) — Official 10-task LITE × 16-condition core matrix (Official AtCoder Human Elo & Percentile on all 2,200 sealed `private_lite` seeds).
- [`prompt_div_report.md`](alebench_lite/prompt_div_report.md) — Axis B 6-rung Prompting-to-Harness sweep across all 10 LITE tasks (120 new runs).
