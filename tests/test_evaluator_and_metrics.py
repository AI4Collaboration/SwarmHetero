"""Unit tests for evaluator (including Cython compilation & deepcopy isolation) and diversity metrics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.evaluator import evaluate_solver
from swarm_diversity.config import CONDITIONS_BY_ID
from swarm_diversity.metrics import (
    classify_paradigm_tags,
    compute_swarm_diversity_metrics,
    effective_channel_count,
    extract_ast_features,
    harmonic_mean,
    shannon_entropy_bits,
)
from swarm_diversity.openrouter_client import LLMResponse
from swarm_diversity.swarm_runner import SwarmRunner, parse_llm_code_response


def test_parse_llm_code_response():
    txt = """Strategy: use Cython tarjan DFS.
```cython
def helper(int x):
    return x + 1
```
```python
import _fast_ext
class Solver:
    def solve(self, problem):
        return _fast_ext.helper(problem)
```"""
    note, cy, py = parse_llm_code_response(txt)
    assert "Cython" in note
    assert "def helper" in cy
    assert "class Solver" in py


def test_effective_channel_count_bounds():
    c1 = extract_ast_features("def f(x):\n    return [i*2 for i in x]")
    c2 = extract_ast_features("def g(y):\n    return [j*2 for j in y]")
    c3 = extract_ast_features(
        "import scipy.linalg as la\nimport numba\n@numba.njit\ndef h(a): return la.eigh(a)"
    )
    k_same, cos_same = effective_channel_count([c1, c2])
    k_diff, cos_diff = effective_channel_count([c1, c3])
    assert k_same < k_diff
    assert cos_same > cos_diff
    assert 1.0 <= k_same <= 2.0
    assert 1.0 <= k_diff <= 2.0


def test_weight_entropy_symmetry():
    assert abs(shannon_entropy_bits(["d", "d", "d"]) - 0.0) < 1e-9
    assert abs(shannon_entropy_bits(["d", "d", "k"]) - 0.918295834) < 1e-6
    assert abs(shannon_entropy_bits(["d", "k", "g"]) - 1.584962501) < 1e-6


def test_evaluator_python_and_cython_on_articulation_points():
    py_code = """
import _fast_ext

class Solver:
    def solve(self, problem):
        return {"articulation_points": _fast_ext.find_ap(problem["num_nodes"], problem["edges"])}
"""
    cy_code = """
def find_ap(int n, list edges):
    if n == 0:
        return []
    cdef list adj = [[] for _ in range(n)]
    cdef int u, v
    for e in edges:
        u = e[0]
        v = e[1]
        adj[u].append(v)
        adj[v].append(u)
    cdef list disc = [-1] * n
    cdef list low = [0] * n
    cdef list parent = [-1] * n
    cdef list is_ap = [False] * n
    cdef int timer = 0
    cdef int start, idx, children, pu
    cdef list stack, neighbors
    for start in range(n):
        if disc[start] != -1:
            continue
        disc[start] = low[start] = timer
        timer += 1
        stack = [(start, 0)]
        children = 0
        while stack:
            u, idx = stack[-1]
            neighbors = adj[u]
            if idx < len(neighbors):
                stack[-1] = (u, idx + 1)
                v = neighbors[idx]
                if disc[v] == -1:
                    parent[v] = u
                    if u == start:
                        children += 1
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    pu = parent[u]
                    if low[u] < low[pu]:
                        low[pu] = low[u]
                    if pu != start and low[u] >= disc[pu]:
                        is_ap[pu] = True
        if children > 1:
            is_ap[start] = True
    return [i for i in range(n) if is_ap[i]]
"""
    res = evaluate_solver(
        task_name="articulation_points",
        solver_code=py_code,
        cython_code=cy_code,
        split="dev",
        repeats=2,
        enable_profile=True,
        enable_scaling=True,
        enable_stress=True,
    )
    assert res.compile_ok, res.error_msg
    assert res.valid, res.error_msg
    assert res.speedup > 2.0, f"Expected >2x speedup with Cython Tarjan, got {res.speedup}"
    assert "Scaling Probe" in res.scaling_report
    assert "Instance Diagnostics" in res.stress_report
    assert len(res.profile_report) > 20
    assert "cython_native" in classify_paradigm_tags(py_code, cy_code)


def test_all_new_mechanisms_budget_and_protocol():
    import asyncio, tempfile
    from pathlib import Path

    valid_solver_reply = """Strategy: fast iterative Tarjan in pure Python.
```python
class Solver:
    def solve(self, problem):
        n = problem["num_nodes"]
        adj = [[] for _ in range(n)]
        for u, v in problem["edges"]:
            adj[u].append(v)
            adj[v].append(u)
        disc = [-1] * n
        low = [0] * n
        parent = [-1] * n
        is_ap = [False] * n
        timer = 0
        for s in range(n):
            if disc[s] != -1:
                continue
            disc[s] = low[s] = timer
            timer += 1
            stack = [(s, 0)]
            children = 0
            while stack:
                u, idx = stack[-1]
                nb = adj[u]
                if idx < len(nb):
                    stack[-1] = (u, idx + 1)
                    v = nb[idx]
                    if disc[v] == -1:
                        parent[v] = u
                        if u == s:
                            children += 1
                        disc[v] = low[v] = timer
                        timer += 1
                        stack.append((v, 0))
                    elif v != parent[u]:
                        if disc[v] < low[u]:
                            low[u] = disc[v]
                else:
                    stack.pop()
                    if stack:
                        pu = parent[u]
                        if low[u] < low[pu]:
                            low[pu] = low[u]
                        if pu != s and low[u] >= disc[pu]:
                            is_ap[pu] = True
            if children > 1:
                is_ap[s] = True
        return {"articulation_points": [i for i in range(n) if is_ap[i]]}
```"""

    class MockClient:
        def __init__(self):
            self.calls = []
        async def complete(self, model_short_id, system_prompt, user_prompt, temperature=None):
            self.calls.append((model_short_id, "DO NOT output full implementation code" in system_prompt or "DO NOT write full code yet" in system_prompt))
            is_talk = self.calls[-1][1]
            txt = (
                "1. Bottleneck: Python list overhead.\n2. Complementarity: fuse CSR arrays + Cython.\n3. Plan: flat int arrays."
                if is_talk
                else valid_solver_reply
            )
            return LLMResponse(
                model_short_id=model_short_id,
                openrouter_id=f"mock/{model_short_id}",
                content=txt,
                reasoning="",
                finish_reason="stop",
                prompt_tokens=100,
                completion_tokens=100,
                reasoning_tokens=0,
                estimated_usd=0.001,
                latency_s=0.01,
                provider="mock",
            )

    async def _run():
        with tempfile.TemporaryDirectory() as td:
            for cid, exp_code, exp_disc in [
                ("W2_DKG_H0_discuss", 9, 3),
                ("W2_DKG_H0_debate2", 6, 6),
                ("W2_DKG_H3_pipeline_aligned", 12, 0),
                ("W2_DKG_H3_pipeline_swapped", 12, 0),
            ]:
                cli = MockClient()
                runner = SwarmRunner(cli, Path(td), dev_repeats=1, test_repeats=1, ood_repeats=1)
                rec = await runner.run_condition_task(CONDITIONS_BY_ID[cid], "articulation_points")
                assert rec["total_calls"] == 12, (cid, rec["total_calls"])
                assert rec["code_calls"] == exp_code, (cid, rec["code_calls"])
                assert rec["discussion_calls"] == exp_disc, (cid, rec["discussion_calls"])
                assert rec["test_valid"], (cid, rec["test_error_type"])
                assert rec["diversity"]["valid_rate"] == 1.0, (cid, rec["diversity"])
                if cid == "W2_DKG_H3_pipeline_aligned":
                    # Verify exact sequential order: D -> K -> G repeated 4 times
                    seq = [s["model_short_id"] for s in rec["steps"]]
                    assert seq == ["deepseek", "kimi", "glm"] * 4, seq
                    roles = [s["role_name"] for s in rec["steps"][:3]]
                    assert roles == ["pipeline_architect", "pipeline_kernel_compiler", "pipeline_boundary_auditor"], roles
                if cid == "W2_DKG_H3_pipeline_swapped":
                    seq = [s["model_short_id"] for s in rec["steps"]]
                    assert seq == ["kimi", "glm", "deepseek"] * 4, seq

    asyncio.run(_run())


if __name__ == "__main__":
    test_parse_llm_code_response()
    test_effective_channel_count_bounds()
    test_weight_entropy_symmetry()
    test_evaluator_python_and_cython_on_articulation_points()
    test_all_new_mechanisms_budget_and_protocol()
    print("ALL TESTS PASSED!")
