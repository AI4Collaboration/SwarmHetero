"""Offline timing protocol checks; no vendored tasks or existing caches."""

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.benchmarks import algotune as at


class _Toy:
    def __init__(self):
        self.calls = []
        self.verified = []

    def generate_problem(self, n, random_seed):
        return [n, random_seed // 2]  # Adjacent seeds can produce identical inputs.

    def solve(self, problem):
        self.calls.append(tuple(problem))
        return problem.pop()  # The verifier must still see the original input.

    def is_solution(self, problem, output):
        self.verified.append(tuple(problem))
        return problem[1] == output


class AlgoTuneTimingTests(unittest.TestCase):
    spec = at.TaskSpec("toy", "synthetic", 2, 4, n_dev=1, n_test=1, n_ood_eval=1)

    def test_disjoint_warmup_and_verified_repeats(self):
        ref = _Toy()
        with tempfile.TemporaryDirectory() as td, patch.object(at, "load_algotune_task", return_value=(ref, "", "")):
            cp = Path(td) / "toy.json"
            with patch.object(at.time, "perf_counter_ns", side_effect=range(0, 24_000_000, 2_000_000)):
                at._write_dataset_cache(self.spec, cp, repeats=2)
            data = pickle.loads(at._split_path(cp, "dev").read_bytes())
            manifest = json.loads(cp.read_bytes())
            self.assertEqual(manifest["timing_protocol"], at._TIMING_PROTOCOL)
            self.assertNotIn("problems", manifest)

        self.assertEqual(len(set(ref.calls)), 9)  # 3 splits × (1 warmup + 2 independent inputs).
        self.assertEqual(len(ref.calls), 9)
        self.assertEqual(len(ref.verified), 6)
        self.assertEqual(data["ref_ms"], [2.0, 2.0])
        task, solver = _Toy(), _Toy()
        with patch.object(at.time, "perf_counter_ns", side_effect=[0, 1_000_000, 2_000_000, 5_000_000]):
            result = at._evaluate_split(task, solver, data)
        self.assertEqual(solver.calls, ref.calls[:3])
        self.assertEqual(task.verified, solver.calls[1:])
        self.assertTrue(result.valid)
        self.assertEqual((result.pass_count, result.total_count), (2, 2))
        self.assertEqual(result.per_instance_speedups, [2.0, 2 / 3])
        self.assertEqual(result.speedup, 1.0)  # Ratio of sums, never best-of or mean of ratios.

    def test_untimed_correct_output_cannot_cover_wrong_timed_output(self):
        data = {"split": "test", "warmup": (0, [2, 0]), "problems": [(1, [2, 1])], "ref_ms": [5.0]}
        task, solver = _Toy(), _Toy()
        with patch.object(at.time, "perf_counter_ns", side_effect=[0, 1000]) as clock:
            solver.solve = lambda p: -1 if clock.call_count % 2 else p[1]
            result = at._evaluate_split(task, solver, data)
        self.assertEqual(task.verified, [(2, 1)])
        self.assertFalse(result.valid)
        self.assertEqual(result.error_type, "verification_failed")
        self.assertEqual((result.pass_count, result.speedup, result.mercy_speedup), (0, 0.0, 1.0))

    def test_constant_generator_fails_closed(self):
        task = _Toy()
        with tempfile.TemporaryDirectory() as td, patch.object(at, "load_algotune_task", return_value=(task, "", "")):
            cp = Path(td) / "toy.pkl"
            with patch.object(task, "generate_problem", side_effect=[[2, 0]] * 100) as generate:
                with self.assertRaisesRegex(RuntimeError, "distinct problems"):
                    at._write_dataset_cache(self.spec, cp, repeats=1)
                self.assertLess(generate.call_count, 100)
            self.assertFalse(cp.exists())


if __name__ == "__main__":
    unittest.main()
