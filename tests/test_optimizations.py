"""Regression and mathematical-equivalence tests for performance optimizations."""

from __future__ import annotations

import ast
import asyncio
import gzip
import json
import os
import sys
import tempfile
import time
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analysis import _load_run_summaries
from swarm_diversity.benchmarks.alebench import RelativeResultsTable
from swarm_diversity.benchmarks.alphaevolve import evaluate_alphaevolve
from swarm_diversity.client import LLMResponse, OpenRouterClient
from swarm_diversity.config import CONDITIONS_BY_ID
from swarm_diversity.fork_eval import DiskEvalCache, ForkWorkerPool
from swarm_diversity.plan import Study, plan
from swarm_diversity.swarm import (
    OpenEndedAdapter,
    _cosine_bag,
    _near_duplicate,
    compact_board,
    compute_emergent_swarm_metrics,
    effective_channel_count,
    extract_ast_features,
    extract_cpp_features,
    run_swarm,
)


def _ref_relative_score(rtype: str, rmax: int, abs_scores: list[list[int]], new_scores: list[int]):
    n_u = len(abs_scores[0])
    totals, new_rel = [0] * n_u, []
    for ns, ex in zip(new_scores, abs_scores):
        cs = [*ex, -1 if ns < 0 else ns]
        if rtype in ("max", "min"):
            val = [s for s in cs if (s >= 0 if rtype == "max" else s > 0)]
            best = (max(val) if rtype == "max" else min(val)) if val else 0
            rl = [
                0 if (u <= 0 or best <= 0) else (
                    (rmax * u // best + (1 if (rmax * u % best) * 2 >= best else 0))
                    if rtype == "max"
                    else (rmax * best // u + (1 if (rmax * best % u) * 2 >= u else 0))
                )
                for u in cs
            ]
        else:
            cnt, n_sub, nl, rmap = Counter(s for s in cs if s >= 0), len(cs), 0, {}
            for s in sorted(cnt, reverse=(rtype == "rank_max")):
                rmap[s] = round(rmax * (1.0 - (nl + (cnt[s] - 1) / 2.0) / n_sub))
                nl += cnt[s]
            rl = [rmap[u] if u >= 0 else 0 for u in cs]
        new_rel.append(rl[-1])
        for u in range(n_u):
            totals[u] += rl[u]
    ov = sum(new_rel)
    return ov, new_rel, sorted([*totals, ov], reverse=True)


def _ref_extract_ast(code: str) -> Counter[str]:
    feats: Counter[str] = Counter()
    for node in ast.walk(ast.parse(code)):
        nt = type(node).__name__
        feats[f"NODE:{nt}"] += 1
        if isinstance(node, ast.Import):
            for a in node.names:
                feats[f"IMP:{a.name.split('.')[0]}"] += 3
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod:
                feats[f"IMP:{mod}"] += 3
            for a in node.names:
                feats[f"SYM:{mod}.{a.name}"] += 2
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                feats[f"CALL:.{fn.attr}"] += 2
            elif isinstance(fn, ast.Name):
                feats[f"CALL:{fn.id}"] += 2
        elif isinstance(node, ast.Attribute):
            feats[f"ATTR:{node.attr}"] += 1
        for ch in ast.iter_child_nodes(node):
            feats[f"EDGE:{nt}->{type(ch).__name__}"] += 1
    return feats


class ForkPoolTests(unittest.TestCase):
    def test_isolation_timeout_crash_and_stdout_safety(self):
        if not ForkWorkerPool.enabled():
            self.skipTest("ForkWorkerPool disabled")
        init_code = r'''
import os, sys, time
def init_server(args):
    return {"base": args["base"]}
def handle_request(pl, ctx):
    mode = pl["mode"]
    if mode == "ok":
        print("noisy stdout {{{ not json")
        sys.stderr.write("noisy stderr\n")
        return {"val": ctx["base"] + pl["x"], "has_secret": "OPENAI_API_KEY" in os.environ}
    if mode == "crash":
        os._exit(42)
    if mode == "timeout":
        time.sleep(5.0)
        return {"val": -1}
'''
        pool = ForkWorkerPool(max_total_servers=2)
        try:
            with patch.dict(os.environ, {"OPENAI_API_KEY": "top-secret"}):
                r1 = pool.evaluate(("k",), init_code, {"base": 10}, {"mode": "ok", "x": 5}, timeout=5.0)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["result"], {"val": 15, "has_secret": False})

            r_crash = pool.evaluate(("k",), init_code, {"base": 10}, {"mode": "crash"}, timeout=5.0)
            self.assertFalse(r_crash["ok"])
            self.assertTrue(r_crash.get("crashed"))

            t0 = time.perf_counter()
            r_to = pool.evaluate(("k",), init_code, {"base": 10}, {"mode": "timeout"}, timeout=0.15)
            self.assertLess(time.perf_counter() - t0, 1.5)
            self.assertFalse(r_to["ok"])
            self.assertTrue(r_to.get("timeout"))

            # Warm server remains healthy after both a child crash and a child timeout.
            r2 = pool.evaluate(("k",), init_code, {"base": 10}, {"mode": "ok", "x": 7}, timeout=5.0)
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["result"]["val"], 17)
        finally:
            pool.shutdown()

    def test_disk_eval_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            c = DiskEvalCache("unit", root=Path(td))
            self.assertIsNone(c.get("missing"))
            c.put("k1", {"valid": True, "score": 42.5})
            self.assertEqual(c.get("k1"), {"valid": True, "score": 42.5})


class ExactEquivalenceTests(unittest.TestCase):
    def test_single_pass_boundaries_caps_and_bigrams(self):
        features = extract_cpp_features("Queue priority_queue myqueue πqueue " + "for " * 500)
        self.assertEqual(features["KW:queue"], 1)
        self.assertEqual(features["KW:priority_queue"], 1)
        self.assertEqual(features["KW:for"], 20)
        self.assertEqual(sum(v for k, v in features.items() if k.startswith("BG:")), 399)
        cy = extract_ast_features("", "cdef double*vector; cpdef double* x; cdef_")
        self.assertEqual(cy["CYKW:double*"], 2)
        self.assertEqual(cy["CYKW:vector"], 2)
        self.assertEqual(cy["CYKW:cdef"], 2)

    def test_jaccard_cutoff_including_empty_and_equal_sets(self):
        a = frozenset(map(str, range(25)))
        self.assertTrue(_near_duplicate(frozenset(), frozenset()))
        self.assertTrue(_near_duplicate(a, frozenset(map(str, range(23)))))
        self.assertFalse(_near_duplicate(a, frozenset(map(str, range(22)))))
        self.assertFalse(_near_duplicate(a, frozenset(map(str, range(2, 27)))))

    def test_ale_relative_results_exact_all_modes(self):
        rng = np.random.default_rng(123)
        for rtype in ("max", "min", "rank_max", "rank_min"):
            base = rng.integers(-1, 50, size=(25, 40)).tolist()
            tbl = RelativeResultsTable(rtype, 10**9, base)
            # Test both normal scores and record-breaking scores (triggers incremental delta rows!).
            for cand in (
                rng.integers(-1, 50, size=25).tolist(),
                [100 if i % 3 == 0 else (-1 if i % 5 == 0 else 1) for i in range(25)],
                [0] * 25,
                [-1] * 25,
            ):
                got = tbl.recalculate_relative_score(cand)
                exp = _ref_relative_score(rtype, 10**9, base, cand)
                self.assertEqual(got, exp, f"Mismatch for rtype={rtype}")

    def test_alphaevolve_vectorized_verifiers_valid_and_invalid(self):
        with patch.dict(os.environ, {"SWARM_DISABLE_DISK_CACHE": "1"}):
            # Cap set: valid {0,1}^n vs invalid 3-AP {(0..0), (1..1), (2..2)}
            r_ok = evaluate_alphaevolve(
                "ae_cap_set_f3_6",
                "import numpy as np\ndef construct(n=6, seed=0): return np.array([[0]*n, [1]*n])\n",
            )
            self.assertTrue(r_ok.valid)
            self.assertEqual(r_ok.dev_score, 2.0)

            r_bad = evaluate_alphaevolve(
                "ae_cap_set_f3_6",
                "import numpy as np\ndef construct(n=6, seed=0): return np.array([[0]*n, [1]*n, [2]*n])\n",
            )
            self.assertFalse(r_bad.valid)
            self.assertIn("3-AP", r_bad.error)

            # Extremal girth-5: valid path vs C3 vs C4
            r_g_ok = evaluate_alphaevolve("ae_extremal_girth5", "def construct(n=40, seed=0): return [(0,1),(1,2),(2,3),(3,4),(4,0)]\n")
            self.assertTrue(r_g_ok.valid)
            self.assertEqual(r_g_ok.dev_score, 5.0)
            r_c3 = evaluate_alphaevolve("ae_extremal_girth5", "def construct(n=40, seed=0): return [(0,1),(1,2),(2,0)]\n")
            self.assertFalse(r_c3.valid)
            self.assertIn("C3", r_c3.error)
            r_c4 = evaluate_alphaevolve("ae_extremal_girth5", "def construct(n=40, seed=0): return [(0,1),(1,2),(2,3),(3,0)]\n")
            self.assertFalse(r_c4.valid)
            self.assertIn("C4", r_c4.error)

            # Hexagon packing: valid spaced vs overlapping
            r_h_ok = evaluate_alphaevolve("ae_hexagon_packing", "import numpy as np\ndef construct(n=11, seed=0): return np.array([[i*2.5, 0.0, 0.0] for i in range(n)])\n")
            self.assertTrue(r_h_ok.valid)
            r_h_bad = evaluate_alphaevolve("ae_hexagon_packing", "import numpy as np\ndef construct(n=11, seed=0): return np.array([[i*0.5, 0.0, 0.0] for i in range(n)])\n")
            self.assertFalse(r_h_bad.valid)
            self.assertIn("overlap", r_h_bad.error.lower())

            # Sums and differences
            r_sd = evaluate_alphaevolve("ae_sums_and_differences", "def construct(max_val=120, seed=0): return [0, 1, 3, 7]\n")
            self.assertTrue(r_sd.valid)

    def test_adrs_llm_sql_sorted_lcp_matches_trie(self):
        from swarm_diversity.benchmarks.adrs import _ADRS_ENGINE
        ns: dict = {}
        exec(_ADRS_ENGINE, ns)
        fast_fn = ns["_exact_prefix_hit_pct"]
        import pandas as pd

        rng = np.random.default_rng(7)
        alphabet = ["a", "b", "c", "ab", "aa", ""]
        rows = [[alphabet[int(rng.integers(0, len(alphabet)))] for _ in range(5)] for _ in range(120)]
        df = pd.DataFrame(rows, columns=[f"c{i}" for i in range(5)])

        # Exact reference Trie LCP
        class _Node:
            def __init__(self):
                self.ch = {}
        root = _Node()
        tot_hit = tot_len = 0
        for r in rows:
            s = "".join(r)
            tot_len += len(s)
            cur = root
            h = 0
            for c in s:
                if c in cur.ch:
                    h += 1
                    cur = cur.ch[c]
                else:
                    break
            tot_hit += h
            cur = root
            for c in s:
                cur = cur.ch.setdefault(c, _Node())
        expected_pct = 100.0 * tot_hit / tot_len
        self.assertAlmostEqual(fast_fn(df), expected_pct, places=12)
        self.assertAlmostEqual(fast_fn(df.iloc[::-1]), expected_pct, places=12)
        self.assertEqual(fast_fn(pd.DataFrame([["长"], ["长"], ["长行"], [""]])), 50.0)

    def test_ast_and_emergent_metrics_exact_match(self):
        codes = [
            "import numpy as np\ndef f(x):\n    return np.sum(x) + 1\n",
            "import math\nfrom collections import Counter\ndef g(x):\n    return sum(math.sqrt(v) for v in x)\n",
            "import numpy as np\ndef f(x):\n    return np.sum(x) + 2\n",
            "import numpy as np\nimport math\ndef h(x):\n    return np.sum(x) + math.sqrt(len(x))\n",
        ]
        for c in codes:
            self.assertEqual(extract_ast_features(c), _ref_extract_ast(c))

        steps = [
            {"round_idx": 1, "agent_idx": 0, "model_short_id": "deepseek", "code": codes[0], "dev_valid": True, "board_note": "try sum"},
            {"round_idx": 1, "agent_idx": 1, "model_short_id": "kimi", "code": codes[1], "dev_valid": True, "board_note": "try sqrt"},
            {"round_idx": 2, "agent_idx": 0, "model_short_id": "deepseek", "code": codes[2], "dev_valid": True, "board_note": "Agent 1 idea", "parent_agents": [1]},
            {"round_idx": 2, "agent_idx": 1, "model_short_id": "kimi", "code": codes[3], "dev_valid": True, "board_note": "hybrid Agent 0", "parent_agents": [0]},
        ]
        got = compute_emergent_swarm_metrics(["deepseek", "kimi"], steps, extract_ast_features, "dev_valid", steps[-1])
        # Reference check of K* and fork rates
        bags = [_ref_extract_ast(s["code"]) for s in steps]
        self.assertAlmostEqual(got["k_star_ast_valid"], effective_channel_count(bags)[0], places=12)
        self.assertAlmostEqual(got["k_valid_r1"], effective_channel_count(bags[:2])[0], places=12)
        self.assertAlmostEqual(got["k_valid_r2"], effective_channel_count(bags[2:])[0], places=12)
        # Step 3 (kimi) is close to step 0 (deepseek) -> cross-family champion fork
        self.assertGreater(_cosine_bag(bags[3], bags[0]), 0.65)
        self.assertTrue(got["champion_from_peer_ast"])
        self.assertTrue(got["champion_cross_family_ast"])


class PipelineAndCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_pipelined_eval_overlaps_with_slow_peer_and_dedups(self):
        cond = replace(CONDITIONS_BY_ID["V3_N3_K3_DKG"], rounds=1)
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        eval_calls = []

        class _Client:
            async def complete(self, m, s, u, temperature=0.4):
                if m == "kimi":
                    # Waiting for all model responses before evaluating deadlocks here.
                    await asyncio.wait_for(started.wait(), 2)
                # DeepSeek and GLM emit identical code to verify in-flight dedup.
                code = "x = 'shared'" if m in ("deepseek", "glm") else "x = 'kimi'"
                return LLMResponse(m, m, f"```python\n{code}\n```", "", "stop", 100, 20, 0, 0.001, 0, "mock", cached_tokens=60)

        def slow_eval(tn, code, sealed):
            if not sealed:
                eval_calls.append(code)
                loop.call_soon_threadsafe(started.set)
            return True, 2.0, 2.0, 0.08, ""

        ad = OpenEndedAdapter("syn", "t", "d", "h", "sys", "x", slow_eval)
        rec = await run_swarm(_Client(), cond, ad, compact=True)
        self.assertEqual(len(eval_calls), 2)
        self.assertEqual([s["agent_idx"] for s in rec["steps"]], [0, 1, 2])
        self.assertEqual(rec["steps"][0]["cached_tokens"], 60)

    async def test_client_tracks_cached_tokens_stats(self):
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 750}},
            })
        client = OpenRouterClient(base_url="http://localhost", api_key="EMPTY", max_calls=2)
        await client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client._cooldown = lambda *a: 0
        client._disable_stream = True
        try:
            resp = await client.complete("deepseek", "sys", "usr")
            self.assertEqual(resp.cached_tokens, 750)
            st = client.stats()
            self.assertEqual(st["cached_tokens"], 750)
            self.assertEqual(st["cache_hit_pct"], 75.0)
        finally:
            await client.aclose()

    def test_kv_prefix_cache_ordering_and_stat_index_invalidation(self):
        ad = OpenEndedAdapter("syn", "t", "d", "h", "sys", "x", lambda *a: (True, 1.0, 1.0, 0.0, ""))
        e1 = [{"agent_idx": 0, "round_idx": 1, "code": "x = " + "1" * 500, "dev_valid": True, "dev_score": 10.0, "board_note": "r1"}]
        e2 = [*e1, {"agent_idx": 1, "round_idx": 2, "code": "x = 2", "dev_valid": False, "dev_score": 0.0, "board_note": "r2 fail", "error": "boom"}]
        b1 = compact_board(e1, ad, 3)
        b2 = compact_board(e2, ad, 3)
        self.assertLess(b1.index("Verified Code in Room"), b1.index("Recent Room Activity"))
        # Entire verified-code block stays byte-identical at the start of b1 and b2!
        prefix_end = b1.index("\n--- Recent Room Activity ---")
        self.assertEqual(b1[:prefix_end], b2[:prefix_end])

        # Verify stat-validated cache invalidates immediately when gzip archive changes.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "runs.jsonl.gz"
            cid = "V3_N3_K3_DKG"
            steps = [dict(agent_idx=i % 3, round_idx=i // 3 + 1, finish_reason="stop") for i in range(12)]
            with gzip.open(p, "wt") as f:
                f.write(json.dumps(dict(condition_id=cid, task_name="t1", steps=steps)) + "\n")
            self.assertEqual(len(_load_run_summaries(p)), 1)
            st = Study("adrs", "v3_n3", "out", ["t1", "t2"], [cid])
            self.assertEqual(plan(st, Path(td), "p1").pending, [("t2", cid)])
            # Overwrite with 2 completed records (new size/mtime -> must invalidate immediately!)
            with gzip.open(p, "wt") as f:
                f.write(json.dumps(dict(condition_id=cid, task_name="t1", steps=steps)) + "\n")
                f.write(json.dumps(dict(condition_id=cid, task_name="t2", steps=steps)) + "\n")
            self.assertEqual(len(_load_run_summaries(p)), 2)
            self.assertEqual(plan(st, Path(td), "p1").pending, [])


if __name__ == "__main__":
    unittest.main()
