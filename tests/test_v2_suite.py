"""Unit tests for pure Self-Organizing SwarmHetero (4 OSS families @ reasoning=high, 100 open-ended tasks)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.adrs.evaluator import ADRS_4_TASKS, evaluate_adrs
from swarm_diversity.alebench.data import RelativeResultsTable
from swarm_diversity.alphaevolve.evaluator import ALPHAEVOLVE_16_TASKS, evaluate_alphaevolve
from swarm_diversity.blackboard import (
    compute_emergent_swarm_metrics,
    parse_swarm_metadata,
    render_blackboard,
)
from swarm_diversity.config import (
    ALE_25_FAST_TASKS,
    ALGOTUNE_55_TASKS,
    MODELS,
    SWARM_N4_CONDITIONS,
    SWARM_N16_CONDITIONS,
)
from swarm_diversity.metrics import extract_ast_features, shannon_entropy_bits


def test_swarm_config_and_marginal_balance() -> None:
    assert set(MODELS.keys()) == {"deepseek", "kimi", "glm", "nemotron"}
    for m in MODELS.values():
        assert m.reasoning == {"effort": "high"}
    assert len(ADRS_4_TASKS) + len(ALPHAEVOLVE_16_TASKS) + len(ALGOTUNE_55_TASKS) + len(ALE_25_FAST_TASKS) == 100
    assert len(SWARM_N4_CONDITIONS) == 16
    assert len(SWARM_N16_CONDITIONS) == 5

    for tag, exp_ent in [("swarm_k1", 0.0), ("swarm_k2", 1.0), ("swarm_k3", 1.5), ("swarm_k4", 2.0)]:
        grp = [c for c in SWARM_N4_CONDITIONS if c.group_tag == tag]
        counts = Counter(m for c in grp for m in c.roster)
        assert len(set(counts.values())) == 1 and set(counts.keys()) == set(MODELS.keys()), f"Unbalanced {tag}: {counts}"
        for c in grp:
            assert abs(shannon_entropy_bits(c.roster) - exp_ent) < 1e-6
            assert len(c.roster) * c.rounds == 12
    print("  [PASS] test_swarm_config_and_marginal_balance (K=1->2->3->4 exact 0/1/1.5/2 bits & exact 1/4 balance)")


def test_blackboard_free_chat_and_posthoc_metrics() -> None:
    sample = (
        "Agent 1's LP relaxation is super fast, let's combine it with Agent 2's boundary guard.\n"
        "```python\ndef f(x): return x + 1\n```"
    )
    meta = parse_swarm_metadata(sample, has_code=True)
    assert meta.action == "code"
    assert meta.parent_agents == [1, 2]
    assert "LP relaxation" in meta.board_note

    steps = [
        {"round_idx": 1, "agent_idx": 0, "action": "code", "parent_agents": [], "board_note": "try A", "code": "def f(x):\n    y = x + 1\n    return y * 2", "dev_valid": True, "dev_score": 1.0},
        {"round_idx": 1, "agent_idx": 1, "action": "code", "parent_agents": [], "board_note": "try B", "code": "def f(x):\n    z = [i for i in range(x)]\n    return sum(z)", "dev_valid": True, "dev_score": 2.0},
        {"round_idx": 2, "agent_idx": 0, "action": "code", "parent_agents": [1], "board_note": "Building on Agent 1", "code": "def f(x):\n    z = [i for i in range(x)]\n    return sum(z) + 1", "dev_valid": True, "dev_score": 3.0},
    ]
    bb = render_blackboard(steps, agent_idx=3, score_key="dev_score", valid_key="dev_valid", code_lang="python")
    assert "SHARED ROOM" in bb and "Agent 1" in bb and "deepseek" not in bb.lower()

    em = compute_emergent_swarm_metrics(
        roster=("deepseek", "kimi", "glm", "nemotron"),
        steps=steps,
        code_feat_fn=extract_ast_features,
        valid_key="dev_valid",
        best_step=steps[-1],
    )
    assert em["champion_from_peer_ast"] and em["champion_cross_family_ast"]
    assert em["r2plus_cross_family_ref_rate"] == 1.0
    print("  [PASS] test_blackboard_free_chat_and_posthoc_metrics")


def test_evaluators() -> None:
    r1 = evaluate_adrs(
        "adrs_cant_be_late",
        "class SpotPolicy:\n  def step(self, hs, lc, el, wd, th, dh, oh, gh, h):\n    return 'ON_DEMAND' if th-wd+oh+gh>=dh-el else ('SPOT' if hs else 'NONE')\n",
        eval_sealed=True,
    )
    assert r1.valid and r1.dev_score > 0 and r1.test_score > 0
    r2 = evaluate_alphaevolve("ae_erdos_minimum_overlap", "import numpy as np\ndef construct(n=120, seed=0): return np.full(n, 0.5)\n", eval_sealed=True)
    assert r2.valid and abs(r2.dev_score - 2.0) < 1e-4
    rel = RelativeResultsTable("max", 1000, [[100, 50], [200, 100]])
    overall, _, _ = rel.recalculate_relative_score([100, 200])
    assert overall == 2000
    print("  [PASS] test_evaluators (ADRS + AlphaEvolve + ALE-Bench)")


def test_algotune_and_stats() -> None:
    from swarm_diversity.cross_benchmark import _paired_stats
    from swarm_diversity.evaluator import load_algotune_task

    assert len(ALGOTUNE_55_TASKS) == 55
    # Verify both PascalCase and lowercase algotune_tasks.base shims load cleanly
    for name in ("graph_coloring_assign", "cholesky_factorization", "ode_lorenz96_nonchaotic"):
        task, desc, src = load_algotune_task(name)
        assert task is not None and "def solve" in src
    st = _paired_stats([2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], n_boot=500)
    assert st["wins"] == 6 and st["losses"] == 0 and st["delta"] > 0 and st["wilcoxon_p"] < 0.05
    print("  [PASS] test_algotune_and_stats (55-task shim + paired Wilcoxon/bootstrap)")


def test_v3_full_harness_and_dkg_balance() -> None:
    from swarm_diversity.config import V3_N3_CONDITIONS, V3_N6_CONDITIONS, V3_N12_CONDITIONS, V3_N18_CONDITIONS

    # Exact 1/3 D + 1/3 K + 1/3 G balance across every V3 level (ZERO Nemotron)
    for tag, grp in [
        ("v3_n3_k1", [c for c in V3_N3_CONDITIONS if c.k_families == 1]),
        ("v3_n3_k2", [c for c in V3_N3_CONDITIONS if c.k_families == 2]),
        ("v3_n3_k3", [c for c in V3_N3_CONDITIONS if c.k_families == 3]),
    ]:
        cnt = Counter(m for c in grp for m in c.roster)
        assert set(cnt.keys()) == {"deepseek", "kimi", "glm"} and len(set(cnt.values())) == 1, f"Unbalanced {tag}: {cnt}"
        for c in grp:
            assert len(c.roster) * c.rounds == 12
    for grp, exp_n in [(V3_N6_CONDITIONS, 6), (V3_N12_CONDITIONS, 12), (V3_N18_CONDITIONS, 18)]:
        assert len(grp) == 4
        for c in grp:
            assert c.swarm_size == exp_n and c.rounds == 4 and "nemotron" not in c.roster

    # Verify full-harness blackboard: 10KB code un-truncated, Cython rendered, ALE strict AC ranking, peer fail tags!
    big_py = "def solve(x):\n" + "    x = x + 1\n" * 600 + "    return x\n"  # >8000 chars
    cy_src = "# distutils: language = c++\ncpdef int fast_kernel(int n): return n * 2\n"
    entries = [
        {"round_idx": 1, "agent_idx": 0, "board_note": "Cython kernel note", "code": big_py, "cython_code": cy_src, "dev_valid": True, "dev_score": 42.0, "summary_line": "cython=yes"},
        {"round_idx": 1, "agent_idx": 1, "board_note": "", "code": "bad()", "cython_code": "", "dev_valid": False, "dev_score": 0.0, "error": "TLE: Exceeded 2.0s"},
    ]
    bb = render_blackboard(entries, agent_idx=2, score_key="dev_score", valid_key="dev_valid", code_lang="python")
    assert "return x" in bb, "Code should NOT be truncated at 2200 chars!"
    assert "```cython" in bb and "fast_kernel" in bb, "Cython kernel MUST be visible on blackboard!"
    assert "TLE: Exceeded 2.0s" in bb, "Peer failure tag should be visible in room activity!"

    # Verify ALE strict ranking: 5/5 AC beats 1/5 partial AC even on minimize with smaller score
    ale_entries = [
        {"round_idx": 1, "agent_idx": 0, "code": "int main(){return 0;}", "pub_has_ac": True, "pub_all_ac": False, "pub_ac_count": 1, "pub_mean_ac_score": 5.0},
        {"round_idx": 1, "agent_idx": 1, "code": "int main(){return 1;}", "pub_has_ac": True, "pub_all_ac": True, "pub_ac_count": 5, "pub_mean_ac_score": 50.0},
    ]
    bb_ale = render_blackboard(
        ale_entries, agent_idx=2, score_key="pub_mean_ac_score", valid_key="pub_has_ac", code_lang="cpp",
        higher_is_better=False,
        rank_key_fn=lambda e: (1 if e.get("pub_all_ac") else 0, int(e.get("pub_ac_count", 0)), -float(e.get("pub_mean_ac_score", 0.0))),
    )
    assert bb_ale.index("Agent 1") < bb_ale.index("Agent 0"), "5/5 AC MUST rank above 1/5 partial AC on ALE minimize!"

    # Verify Cython-aware K*_AST separates identical solver.py wrappers with different Cython kernels
    steps_cy = [
        {"round_idx": 1, "agent_idx": 0, "code": "import _fast_ext\nclass Solver:\n def solve(self,p): return _fast_ext.f(p)", "cython_code": "from libcpp.vector cimport vector\ncdef int a(int x) nogil: return x", "dev_valid": True},
        {"round_idx": 1, "agent_idx": 1, "code": "import _fast_ext\nclass Solver:\n def solve(self,p): return _fast_ext.f(p)", "cython_code": "cdef double* p = NULL\nmemcpy(p, p, 8)\n", "dev_valid": True},
    ]
    em = compute_emergent_swarm_metrics(("deepseek", "kimi", "glm"), steps_cy, extract_ast_features, "dev_valid", steps_cy[0])
    assert em["k_star_ast_valid"] > 1.05, f"Cython kernels must differentiate K*_AST! Got {em['k_star_ast_valid']}"
    print("  [PASS] test_v3_full_harness_and_dkg_balance (6 harness fixes + exact 1/3 D+K+G symmetry)")


if __name__ == "__main__":
    test_swarm_config_and_marginal_balance()
    test_blackboard_free_chat_and_posthoc_metrics()
    test_evaluators()
    test_algotune_and_stats()
    test_v3_full_harness_and_dkg_balance()
    print("ALL PURE SELF-ORGANIZING SWARMHETERO TESTS PASSED!")
