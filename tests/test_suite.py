"""Comprehensive unit & integration test suite for SwarmHetero v1.0."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analysis import _iso_metrics, paired_stats, run_iso, run_v3
from swarm_diversity.benchmarks import ADRS_4_TASKS, ALPHAEVOLVE_16_TASKS, evaluate_adrs, evaluate_alphaevolve, load_algotune_task, verify_cython_toolchain
from swarm_diversity.benchmarks.alebench import RelativeResultsTable
from swarm_diversity.client import FatalAuthError, LLMResponse, OpenAICompatibleClient, _AdaptiveLimiter, resolve_chat_completions_url, resolve_model_id
from swarm_diversity.config import (
    ALE_25_FAST_TASKS, ALGOTUNE_55_TASKS, CONDITIONS_BY_ID, MODELS, SUITE_ID_MAP, SWARM_N4_CONDITIONS,
    SWARM_N16_CONDITIONS, V3_I12_R4_CONDITIONS, V3_N3_CONDITIONS, V3_N3_R16_CONDITIONS, V3_N6_CONDITIONS,
    V3_N6_R8_CONDITIONS, V3_N12_CONDITIONS, V3_N18_CONDITIONS, V3_N24_R2_CONDITIONS, V3_N48_R1_CONDITIONS, V3_S1_R48_CONDITIONS,
)
from swarm_diversity.swarm import (
    compute_emergent_swarm_metrics, extract_ast_features, parse_swarm_metadata,
    render_blackboard, run_swarm, shannon_entropy_bits, write_deterministic_gz,
)


def test_mechanisms_against_archive() -> None:
    """Recompute the README's trajectory evidence without writing to results/."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from scripts.offline_mechanisms import analyze_explore_converge, analyze_negative_control_and_specialization

    expected = json.loads((root / "results/v3_analysis/mechanisms_v3.json").read_bytes())
    actual = {"explore_converge_n3r16": analyze_explore_converge(),
              **analyze_negative_control_and_specialization()}
    assert actual == expected
    print("  [PASS] test_mechanisms_against_archive")


def test_config_and_marginal_balance() -> None:
    assert set(MODELS) == {"deepseek", "kimi", "glm", "nemotron"}
    assert all(m.reasoning == {"effort": "high"} for m in MODELS.values())
    assert MODELS["deepseek"].max_tokens == 131072
    assert len(ADRS_4_TASKS) + len(ALPHAEVOLVE_16_TASKS) + len(ALGOTUNE_55_TASKS) + len(ALE_25_FAST_TASKS) == 100
    assert len(SWARM_N4_CONDITIONS) == 16 and len(SWARM_N16_CONDITIONS) == 5

    for tag, exp_ent in [("swarm_k1", 0.0), ("swarm_k2", 1.0), ("swarm_k3", 1.5), ("swarm_k4", 2.0)]:
        grp = [c for c in SWARM_N4_CONDITIONS if c.group_tag == tag]
        cnt = Counter(m for c in grp for m in c.roster)
        assert len(set(cnt.values())) == 1 and set(cnt) == set(MODELS)
        assert all(abs(shannon_entropy_bits(c.roster) - exp_ent) < 1e-6 and len(c.roster) * c.rounds == 12 for c in grp)

    for k in (1, 2, 3):
        grp = [c for c in V3_N3_CONDITIONS if c.k_families == k]
        cnt = Counter(m for c in grp for m in c.roster)
        assert set(cnt) == {"deepseek", "kimi", "glm"} and len(set(cnt.values())) == 1

    for grp, en, er in [(V3_N6_CONDITIONS, 6, 4), (V3_N12_CONDITIONS, 12, 4), (V3_N18_CONDITIONS, 18, 4),
                        (V3_N48_R1_CONDITIONS, 48, 1), (V3_N24_R2_CONDITIONS, 24, 2), (V3_I12_R4_CONDITIONS, 12, 4),
                        (V3_N6_R8_CONDITIONS, 6, 8), (V3_N3_R16_CONDITIONS, 3, 16), (V3_S1_R48_CONDITIONS, 1, 48)]:
        assert len(grp) == 4 and all(c.swarm_size == en and c.rounds == er for c in grp)
    assert Counter(CONDITIONS_BY_ID["V3_S1R48_K3_ROT"].model_for(r, 0) for r in range(1, 49)) == {"deepseek": 16, "kimi": 16, "glm": 16}

    # Verify targeted N=3xR=16 three-axis control suites (decoding + marginally balanced P1 epistemic prompts)
    dec_cs = [CONDITIONS_BY_ID[cid] for cid in SUITE_ID_MAP["v3_n3r16_decode"]]
    assert len(dec_cs) == 9 and all(c.swarm_size == 3 and c.rounds == 16 for c in dec_cs)
    assert CONDITIONS_BY_ID["V3_N3R16_K1_D3_TDIV"].get_temperatures() == (0.1, 0.4, 0.9)
    p1_cs = [CONDITIONS_BY_ID[cid] for cid in SUITE_ID_MAP["v3_n3r16_prompt_p1"]]
    assert len(p1_cs) == 18
    for tag in ("v3_n3r16_kw1_kp1", "v3_n3r16_kw1_kp3", "v3_n3r16_kw3_kp1", "v3_n3r16_kw3_kp3"):
        sub = [c for c in p1_cs if c.group_tag == tag]
        assert len(set(Counter(m for c in sub for m in c.roster).values())) == 1
        assert len(set(Counter(p for c in sub for p in c.get_prompt_postures()).values())) == 1
    print("  [PASS] test_config_and_marginal_balance")


def test_blackboard_dedup_and_emergent_metrics() -> None:
    meta = parse_swarm_metadata("Combine Agent 1 and Agent 2.\n```python\ndef f(x): return x+1\n```", True)
    assert meta.action == "code" and meta.parent_agents == [1, 2]

    big_py = "def solve(x):\n" + "    x = x + 1\n" * 600 + "    return x\n"
    cy = "# distutils: language = c++\ncpdef int fast_k(int n): return n * 2\n"
    bb = render_blackboard([
        {"round_idx": 1, "agent_idx": 0, "board_note": "note", "code": big_py, "cython_code": cy, "dev_valid": True, "dev_score": 42.0},
        {"round_idx": 1, "agent_idx": 1, "board_note": "", "code": "bad()", "cython_code": "", "dev_valid": False, "dev_score": 0.0, "error": "TLE: 2.0s"},
    ], 2, "dev_score", "dev_valid", "python")
    assert "return x" in bb and "```cython" in bb and "TLE: 2.0s" in bb and "deepseek" not in bb.lower()

    base = "\n".join(f"x_{i} = {i} * 2" for i in range(40))
    bb2 = render_blackboard([
        {"round_idx": 1, "agent_idx": 0, "code": base, "dev_valid": True, "dev_score": 100.0},
        {"round_idx": 1, "agent_idx": 1, "code": base + "\nx_99 = 1", "dev_valid": True, "dev_score": 99.0},
        {"round_idx": 1, "agent_idx": 2, "code": "\n".join(f"a_{i} = {i}+3" for i in range(40)), "dev_valid": True, "dev_score": 95.0},
        {"round_idx": 1, "agent_idx": 3, "code": "\n".join(f"b_{i} = {i}-5" for i in range(40)), "dev_valid": True, "dev_score": 90.0},
        {"round_idx": 1, "agent_idx": 4, "code": "\n".join(f"c_{i} = {i}*7" for i in range(40)), "dev_valid": True, "dev_score": 85.0},
    ], 5, "dev_score", "dev_valid", "python", max_top_solutions=6, max_full_code_blocks=3)
    assert "near-identical architecture to #1" in bb2 and "leaderboard summary" in bb2 and bb2.count("```python") == 3

    s1 = [
        {"round_idx": 1, "agent_idx": 0, "model_short_id": "deepseek", "code": "def f(x):\n    return x * 10\n", "dev_valid": True, "dev_score": 10.0, "board_note": "r1"},
        {"round_idx": 2, "agent_idx": 0, "model_short_id": "kimi", "code": "def f(x):\n    return x * 10 + 1\n", "dev_valid": True, "dev_score": 8.0, "board_note": "r2"},
    ]
    assert "[latest]" in render_blackboard(s1, 0, "dev_score", "dev_valid", "python", max_top_solutions=2)
    em = compute_emergent_swarm_metrics(("deepseek",), s1, extract_ast_features, "dev_valid", s1[1])
    assert em["r2plus_ast_cross_family_fork_rate"] == 1.0 and em["champion_cross_family_ast"]

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "det.jsonl.gz"
        assert write_deterministic_gz(p, [{"a": 1}]) is True and write_deterministic_gz(p, [{"a": 1}]) is False
    print("  [PASS] test_blackboard_dedup_and_emergent_metrics")


def test_evaluators_and_unified_swarm() -> None:
    r1 = evaluate_adrs("adrs_cant_be_late", "class SpotPolicy:\n  def step(self, hs, lc, el, wd, th, dh, oh, gh, h):\n    return 'ON_DEMAND' if th-wd+oh+gh>=dh-el else ('SPOT' if hs else 'NONE')\n", True)
    assert r1.valid and r1.dev_score > 0 and r1.test_score > 0
    r2 = evaluate_alphaevolve("ae_erdos_minimum_overlap", "import numpy as np\ndef construct(n=120, seed=0): return np.full(n, 0.5)\n", True)
    assert r2.valid and abs(r2.dev_score - 2.0) < 1e-4
    assert RelativeResultsTable("max", 1000, [[100, 50], [200, 100]]).recalculate_relative_score([100, 200])[0] == 2000
    for tn in ("graph_coloring_assign", "cholesky_factorization", "ode_lorenz96_nonchaotic"):
        t, _, src = load_algotune_task(tn)
        assert t is not None and "def solve" in src
    ok_tc, _ = verify_cython_toolchain()
    assert isinstance(ok_tc, bool)

    # End-to-end test of unified run_swarm() engine with a mock client (including posture, temp, rho_persist & in-round dedup)
    from swarm_diversity.benchmarks.alphaevolve import AlphaEvolveAdapter
    from swarm_diversity.swarm import eval_unique_async
    seen_sp, seen_t = [], []
    class _MockClient:
        async def complete(self, mid, sp, up, temperature=0.4):
            seen_sp.append(sp); seen_t.append(temperature)
            return LLMResponse(mid, mid, "Using uniform 0.5.\n```python\nimport numpy as np\ndef construct(n=120, seed=0): return np.full(n, 0.5)\n```", "", "stop", 10, 20, 0, 0.001, 0.01, "mock")
    from dataclasses import replace
    p1_short = replace(CONDITIONS_BY_ID["V3_N3R16_K3_DKG_P1_HET"], rounds=2, temperatures=(0.1, 0.4, 0.9))
    rec = asyncio.run(run_swarm(_MockClient(), p1_short, AlphaEvolveAdapter("ae_erdos_minimum_overlap")))
    assert rec["best_dev_valid"] and abs(rec["sealed_score"] - 2.0) < 1e-4 and rec["total_calls"] == 6
    assert rec["temperatures"] == [0.1, 0.4, 0.9] and rec["prompt_postures"] == ["explore", "optimize", "audit"]
    assert "rho_persist" in rec["emergent"] and rec["emergent"]["rho_persist"] > 0.0
    assert seen_t[:3] == [0.1, 0.4, 0.9] and all("COGNITIVE POSTURE" in s for s in seen_sp)

    # Verify in-round deduplication calls evaluator only once per unique candidate
    call_cnt = 0
    async def _count_eval(x: str) -> int:
        nonlocal call_cnt; call_cnt += 1; return len(x)
    dedup_out = asyncio.run(eval_unique_async(["aaa", "aaa", "bb", "aaa"], _count_eval))
    assert dedup_out == [3, 3, 2, 3] and call_cnt == 2
    print("  [PASS] test_evaluators_and_unified_swarm")


def test_client_cli_and_analysis() -> None:
    assert issubclass(FatalAuthError, RuntimeError)
    assert resolve_chat_completions_url("http://localhost:8000") == "http://localhost:8000/v1/chat/completions"
    assert resolve_chat_completions_url("https://api.together.xyz/v1/") == "https://api.together.xyz/v1/chat/completions"
    assert resolve_chat_completions_url("https://api.example.com/v2") == "https://api.example.com/v2/chat/completions"

    old = {k: os.environ.get(k) for k in ("SWARM_MODEL_DEEPSEEK", "SWARM_MODELS_JSON")}
    try:
        os.environ["SWARM_MODEL_DEEPSEEK"] = "custom-ds"
        os.environ["SWARM_MODELS_JSON"] = '{"kimi": "local-k"}'
        assert resolve_model_id("deepseek") == "custom-ds" and resolve_model_id("kimi") == "local-k"
        cl = OpenAICompatibleClient(max_concurrency=64, base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
        assert not cl.is_openrouter and cl._model_limiters["glm"].max_limit == 64
        asyncio.run(cl.aclose())
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    async def _aimd() -> None:
        lim = _AdaptiveLimiter(16, 2)
        await lim.on_rate_limit(); assert lim.current_limit == 8
        for _ in range(4):
            await lim.on_success()
        assert lim.current_limit == 9
    asyncio.run(_aimd())

    st = paired_stats([2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [1.0] * 6, n_boot=500)
    assert st["wins"] == 6 and st["p"] < 0.05

    with tempfile.TemporaryDirectory() as td:
        v3 = run_v3(Path(td))
        audited = _iso_metrics(audited=True)
        iso = run_iso(Path(td))
        assert (Path(td) / "fig_v3_iso_optimality.png").is_file()
    deep = audited["primary_40t"][2]
    assert deep["key"] == "N3_R16" and (deep["wins"], deep["losses"], deep["ties"]) == (27, 12, 1)
    assert [round(deep[k], 1) for k in ("hetero_0_100", "homo_0_100", "delta")] == [69.8, 50.1, 19.7]
    assert round(deep["p"], 5) == 0.00032
    assert "boundary_probes" not in audited
    selection = audited["selection_native_n3r16"]
    for name, n, wins, p in (("AlphaEvolve", 16, 11, 0.0245), ("ALE-Bench", 8, 7, 0.0156)):
        stats = selection[name]
        assert (stats["n"], stats["wins"], round(stats["p"], 4)) == (n, wins, p)
    assert v3["total_tasks"] == 100 and round(v3["groups"][0]["score_0_100"], 1) == 43.8 and round(v3["groups"][2]["score_0_100"], 1) == 57.1
    assert round(iso["primary_40t"][2]["hetero_0_100"], 1) == 71.6 and round(iso["primary_40t"][2]["homo_0_100"], 1) == 49.5

    repo = Path(__file__).resolve().parents[1]
    for cmd in ([sys.executable, "scripts/run.py", "--preset", "smoke", "--dry-run"],
                [sys.executable, "scripts/run.py", "--preset", "three_axis", "--dry-run"],
                [sys.executable, "scripts/run.py", "--preset", "wave2", "--dry-run"],
                [sys.executable, "scripts/run.py", "--verify"]):
        subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=True)
    assert {"v3_n3", "v3_scale", "v3_i12_r4", "v3_n6_r8", "v3_n3_r16", "v3_n24_r2", "v3_n48_r1", "v3_s1_r48"}.issubset(SUITE_ID_MAP)
    print("  [PASS] test_client_cli_and_analysis (exact 100T V3 & 40T B=48 metrics verified!)")


if __name__ == "__main__":
    test_config_and_marginal_balance()
    test_blackboard_dedup_and_emergent_metrics()
    test_evaluators_and_unified_swarm()
    test_client_cli_and_analysis()
    test_mechanisms_against_archive()
    print("ALL SWARMHETERO TESTS PASSED!")
