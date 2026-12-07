"""Unit tests for Benchmark 2 (SRBench + LLM-SR) and Benchmark 3 (ALE-Bench) native adapters."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.alebench.data import (
    ALE_16_TASKS,
    ALE_LITE_10,
    ALEStandings,
    RankPerfMap,
    RelativeResultsTable,
    load_ale_problem,
)
from swarm_diversity.alebench.evaluator import ALEEvaluator, extract_cpp_code
from swarm_diversity.alebench.profiles import get_ale_profiles
from swarm_diversity.alebench.runner import extract_cpp_features
from swarm_diversity.metrics import effective_channel_count
from swarm_diversity.srbench.data import SRBENCH_24_TASKS, load_sr_dataset
from swarm_diversity.srbench.evaluator import (
    SREvaluator,
    check_equation_safety,
    extract_python_code,
    nmse_to_skill,
)
from swarm_diversity.srbench.profiles import get_sr_profiles


def test_srbench_evaluator_and_safety() -> None:
    assert len(SRBENCH_24_TASKS) == 24
    ds = load_sr_dataset("strogatz_lv1")
    assert ds.X_train.shape[1] == 2
    assert len(ds.y_id) >= 20 and len(ds.y_ood) >= 20

    ok, _, err = check_equation_safety("import sklearn\ndef equation(X, params): return X[:, 0]")
    assert not ok and "Forbidden" in err

    ok2, _, err2 = check_equation_safety("def foo(X, params): return X[:, 0]")
    assert not ok2 and "Missing" in err2

    code = extract_python_code(
        "STRATEGY: simple quadratic\n```python\nimport numpy as np\ndef equation(X, params):\n"
        "    x0, x1 = X[:, 0], X[:, 1]\n    return params[0]*x0 + params[1]*x1 + params[2]*x0*x1 + params[3]\n```"
    )
    ev = SREvaluator(ds)
    try:
        res_r = ev.evaluate(code, eval_sealed=True, probe_mode="residual_probe")
        assert res_r.valid and res_r.train_nmse is not None and res_r.train_nmse < 0.5
        assert "RESIDUAL CORRELATION PROBE" in res_r.probe_text
        assert res_r.id_nmse is not None and res_r.ood_nmse is not None

        res_e = ev.evaluate(code, eval_sealed=False, probe_mode="extrapolation_audit")
        assert res_e.valid and "BOUNDARY-EXTRAPOLATION" in res_e.probe_text
    finally:
        ev.close()

    assert abs(nmse_to_skill(0.01) - 2.0) < 1e-6
    assert nmse_to_skill(1.5) == 0.0
    assert nmse_to_skill(None) == 0.0

    for h in ("H0_base", "H1_persona", "P2_cognitive", "H2_skills", "H3_harness"):
        profs = get_sr_profiles(h)
        assert len(profs) == 3
    print("  [PASS] test_srbench_evaluator_and_safety")


def test_alebench_standings_and_relative_math() -> None:
    assert len(ALE_LITE_10) == 10
    assert len(ALE_16_TASKS) == 16

    # Check exact RelativeResults math (max & min modes)
    rel_max = RelativeResultsTable("max", 1000, [[100, 50], [200, 100]])
    overall, case_rel, all_sorted = rel_max.recalculate_relative_score([100, 200])
    assert case_rel == [1000, 1000] and overall == 2000 and all_sorted[0] == 2000

    rel_min = RelativeResultsTable("min", 1000, [[100, 200], [50, 100]])
    overall2, case_rel2, _ = rel_min.recalculate_relative_score([50, 100])
    assert case_rel2 == [1000, 500] and overall2 == 1500

    # Check loading real cached ALE-Bench problems (absolute + relative + batch + reactive)
    for pid in ("ahc002", "ahc015", "ahc027"):
        prob = load_ale_problem(pid)
        assert len(prob.pub_case_files) == 5
        assert len(prob.priv_case_files) >= 100
        assert prob.rank_perf.top1_perf > 2500
        # Top-1 score beats human #1 -> rank 1
        r1, _, _ = prob.standings.get_rank_and_score([0] * len(prob.priv_case_files), [False] * len(prob.priv_case_files), True)
        assert r1 == prob.standings.n_humans

    # Check C++ code extraction, compiler error path, and K* feature extraction
    cpp = extract_cpp_code("STRATEGY: test\n```cpp\n#include <iostream>\nint main(){return 0;}\n```")
    assert "#include <iostream>" in cpp
    p0 = load_ale_problem("ahc002")
    ev = ALEEvaluator(p0, n_cores=2)
    ce = ev.evaluate_public("int main( { broken")
    assert not ce.compiled and ce.compile_error

    k_same, _ = effective_channel_count([extract_cpp_features(cpp), extract_cpp_features(cpp)])
    assert abs(k_same - 1.0) < 1e-5

    for h in ("H0_base", "H1_persona", "P2_cognitive", "H2_skills", "H3_harness"):
        profs = get_ale_profiles(h)
        assert len(profs) == 3
    print("  [PASS] test_alebench_standings_and_relative_math")


if __name__ == "__main__":
    test_srbench_evaluator_and_safety()
    test_alebench_standings_and_relative_math()
    print("ALL MULTI-BENCHMARK TESTS PASSED!")
