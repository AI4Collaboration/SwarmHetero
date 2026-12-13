"""Check the README's fixed-budget comparison without executing archived solutions."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from swarm_diversity import analysis
from swarm_diversity.config import SUITE_ID_MAP


class TimingAuditTests(unittest.TestCase):
    def setUp(self):
        names = patch.object(analysis, "ALGOTUNE_SCALE12_NAMES", ["toy"])
        names.start()
        self.addCleanup(names.stop)
        ids = SUITE_ID_MAP["v3_n3_r16"]
        self.source = dict(test_speedup=5, ood_speedup=3, best_valid_test=True, best_valid_ood=True)
        self.blocks = {"N3_R16": {cid: {"toy": self.source} for cid in ids}}
        self.rows = [
            dict(topo="N3_R16", task_name="toy", condition_id=cid,
                 old_test_speedup=5, old_ood_speedup=3, old_test_valid=True, old_ood_valid=True,
                 fresh_test_speedup=2, fresh_ood_speedup=90, fresh_test_valid=True, fresh_ood_valid=False)
            for cid in ids
        ]

    def test_retime_does_not_mutate_archive_or_reward_invalid_solutions(self):
        analysis._apply_timing_audit(self.blocks, dict(timing_protocol="fresh_v2", runs=self.rows))
        for tasks in self.blocks["N3_R16"].values():
            self.assertEqual(tasks["toy"]["test_speedup"], 2)
            self.assertEqual(tasks["toy"]["ood_speedup"], 1)
            self.assertFalse(tasks["toy"]["best_valid_ood"])
        self.assertEqual((self.source["test_speedup"], self.source["ood_speedup"]), (5, 3))

    def test_incomplete_duplicate_or_wrong_measurements_fail_closed(self):
        for rows in (self.rows[:-1], [*self.rows, self.rows[0]],
                     [dict(self.rows[0], old_ood_speedup=4), *self.rows[1:]],
                     [dict(self.rows[0], fresh_test_speedup=float("nan")), *self.rows[1:]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analysis._apply_timing_audit(deepcopy(self.blocks), dict(timing_protocol="fresh_v2", runs=rows))
        with self.assertRaisesRegex(ValueError, "fresh_v2"):
            analysis._apply_timing_audit(self.blocks, dict(timing_protocol="old", runs=self.rows))
