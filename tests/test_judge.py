"""Offline checks for bounded, ordered ALE execution and exact integer scoring."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from swarm_diversity.benchmarks import alebench as ale


class JudgeTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux CPU pinning")
    def test_affinity_and_limits(self):
        core = ale._CORES[0]
        check = ("import json,os,resource; print(json.dumps([sorted(os.sched_getaffinity(0)),"
                 "resource.getrlimit(resource.RLIMIT_AS),resource.getrlimit(resource.RLIMIT_STACK)[0]]))")
        for tool in (ale._PRLIMIT, None):
            with patch.object(ale, "_PRLIMIT", tool):
                cmd = ale._case_command([sys.executable, "-c", check], core, 1 << 30)
                cpu, memory, stack = json.loads(subprocess.check_output(cmd, env=ale.candidate_env()))
                self.assertEqual(cpu, [core])
                self.assertEqual(memory, [1 << 30, 1 << 30])
                self.assertLessEqual(stack, 1 << 28)

    def test_window_refills_before_slowest_case_finishes(self):
        # A fixed batch of two would deadlock until the timeout here.
        third = threading.Event()

        def judge(prob, binary, idx, path):
            if idx == 0:
                self.assertTrue(third.wait(2))
            if idx == 2:
                third.set()
            return ale.CaseEval(idx, idx != 2, "WA" if idx == 2 else "AC", idx, 0.1)

        with ThreadPoolExecutor(2) as pool, patch.object(ale, "_CASE_POOL", pool), \
                patch.object(ale, "_run_case_pinned", judge):
            ev = object.__new__(ale.ALEEvaluator)
            ev.prob, ev.n_cores = None, 2
            for strict, n in [(False, 9), (True, 4)]:
                third.clear()
                cases = ev._cases(Path("mock"), [Path("seed")] * 9, strict)
                self.assertEqual([c.seed_idx for c in cases], list(range(n)))

    def test_pch_is_optional_and_parallel_compiles_coalesce(self):
        calls = []

        def compile_cpp(cmd, **kwargs):
            calls.append(cmd)
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x" * 2048)
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(ale, "BIN_CACHE_DIR", Path(tmp)), \
                patch.object(ale, "_PCH", None), patch.object(ale.subprocess, "run", compile_cpp):
            self.assertTrue(ale.prepare_cpp_header())
            self.addCleanup(ale._PCH.cleanup)
            self.assertTrue(ale.prepare_cpp_header())
            ev = object.__new__(ale.ALEEvaluator)
            program = "#include <bits/stdc++.h>\nint main(){}"
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(len(set(pool.map(ev._compile_cached, [program] * 8))), 1)
            ev._compile_cached("#define VALUE 1\n" + program)
            self.assertEqual(len(calls), 3)
            self.assertIn("-I", calls[1])
            self.assertNotIn("-I", calls[2])

    def test_rounding_and_large_scores_match_scalar(self):
        for mode in ("max", "min", "rank_max", "rank_min"):
            for scale, scores, candidate in [
                (5, [list(range(9))], [7]),
                (10**9, [[2**62, 2**63 - 1]], [1]),
                (10**9, [[2**78, 1]], [2**79]),
                (2**61, [[1, 0]] * 5, [1] * 5),
            ]:
                table = ale.RelativeResultsTable(mode, scale, scores)
                self.assertEqual(table.recalculate_relative_score(candidate), table._scalar_scores(candidate))
