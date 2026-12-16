"""No paid calls: exercise launch ordering, fan-in and evaluator resource bounds."""

import asyncio
import os
import sys
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run
from swarm_diversity.execution import Evaluators
from swarm_diversity.plan import ordered_jobs
from swarm_diversity.benchmarks import algotune
from swarm_diversity.fork_eval import ForkWorkerPool
from swarm_diversity.swarm import OpenEndedAdapter


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    def test_reordered_pending_jobs_are_exact_permutations(self):
        for preset in ["decomp", "decomp_full", "screen", "three_axis"]:
            plans = []
            for study in run.studies(preset, run.TASKS):
                jobs = [(t, c) for t in study.tasks for c in study.conditions]
                plans.append(run.Plan(study, Path(study.name), jobs, 0, 0, 0))
            expected = Counter((p.directory, t, c) for p in plans for t, c in p.pending)
            ordered = ordered_jobs(plans)
            self.assertEqual(Counter((p.directory, t, c) for p, t, c in ordered), expected)
            if preset == "screen":
                models = {m for _, _, cid in ordered[:3] for m in run.CONDITIONS_BY_ID[cid].roster}
                self.assertEqual(models, {"deepseek", "kimi", "glm"})
            plans[0].pending = plans[0].pending[1::3]
            self.assertEqual(len(ordered_jobs(plans)), sum(len(p.pending) for p in plans))

    async def test_adapter_lifetime_is_one_launch(self):
        args = run.parse_args([])
        first, second = Evaluators(args), Evaluators(args)
        task = "ae_circle_packing_square"
        a, b, c = await asyncio.gather(first.adapter("alphaevolve", task), first.adapter("alphaevolve", task),
                                       second.adapter("alphaevolve", task))
        self.assertIs(a, b)
        self.assertIsNot(a, c)

    async def test_missing_adrs_extra_stops_before_provisioning(self):
        evaluators = Evaluators(run.parse_args([]))
        with patch("swarm_diversity.benchmarks.adrs.find_spec", return_value=None), \
                patch("swarm_diversity.benchmarks.adrs.ensure_adrs_cache") as provision:
            with self.assertRaisesRegex(ValueError, "INSTALL_ADRS=1"):
                await evaluators.adapter("adrs", "adrs_cloudcast")
            provision.assert_not_called()

    async def test_cancellation_does_not_duplicate_shared_work(self):
        started, release = threading.Event(), threading.Event()
        calls = []

        def evaluate(task, code, sealed):
            calls.append(sealed)
            started.set()
            if not release.wait(timeout=3):
                raise TimeoutError()
            return True, 1.0, float(sealed), 0.0, ""

        def adapter():
            return OpenEndedAdapter("mock", "example", "", "", "", "", evaluate)

        a = adapter()
        first = asyncio.create_task(a._eval("x", False))
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        second = asyncio.create_task(a._eval("x", False))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        release.set()
        self.assertTrue((await second)[0])
        await a._eval("x", False)
        self.assertEqual(calls, [False])
        self.assertEqual((await a._eval("x", True))[2], 1.0)
        await adapter()._eval("x", False)
        self.assertEqual(calls, [False, True, False])


class WorkerTests(unittest.TestCase):
    def test_server_limit_includes_busy_and_starting_servers(self):
        lock = threading.Lock()
        opened = []
        first, release = threading.Event(), threading.Event()

        class Server:
            def __init__(self, *args):
                self.proc = self
                self.alive = True
                with lock:
                    opened.append(self)

            def poll(self):
                return None

            def call(self, *args, **kwargs):
                first.set()
                if not release.wait(2):
                    raise RuntimeError("blocked")
                return {"ok": True}

            def close(self):
                self.alive = False

        pool = ForkWorkerPool(1)
        self.addCleanup(pool.shutdown)
        with patch("swarm_diversity.fork_eval._ForkServer", Server), ThreadPoolExecutor(6) as ex:
            jobs = [ex.submit(pool.evaluate, ("example",), "", {}, {}, 1.0) for _ in range(6)]
            self.assertTrue(first.wait(1))
            release.set()
            self.assertTrue(all(j.result(2)["ok"] for j in jobs))
            self.assertEqual(len(opened), 1)

    def test_timed_evaluations_are_not_disk_hits(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"SWARM_DISABLE_DISK_CACHE": "0"}):
            path = Path(td) / "split.json"
            split = algotune._split_path(path, "test")
            split.touch()
            result = algotune.EvalResult(True, 1, 1, 10, 10, 1, 1)
            with patch.object(algotune, "build_or_load_dataset_cache", return_value=path), \
                    patch.object(ForkWorkerPool, "enabled", return_value=True), \
                    patch.object(algotune._AT_POOL, "evaluate", return_value={"ok": True, "result": result.to_dict()}) as ev:
                for _ in range(2):
                    algotune.evaluate_solver("qp", "class Solver: pass", split="test")
                self.assertEqual(ev.call_count, 2)
                path.touch()
                path.replace(split)
                algotune.evaluate_solver("qp", "class Solver: pass", split="test")
                self.assertNotEqual(ev.call_args_list[0].args[0], ev.call_args_list[-1].args[0])
