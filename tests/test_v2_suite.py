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


if __name__ == "__main__":
    test_swarm_config_and_marginal_balance()
    test_blackboard_free_chat_and_posthoc_metrics()
    test_evaluators()
    test_algotune_and_stats()
    print("ALL PURE SELF-ORGANIZING SWARMHETERO TESTS PASSED!")
