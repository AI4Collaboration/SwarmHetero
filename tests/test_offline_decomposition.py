"""Verify offline selection-vs-communication decomposition artifacts without executing solutions."""

import json
import unittest
from pathlib import Path

from swarm_diversity.config import RESULTS_DIR

ANALYSIS_DIR = RESULTS_DIR / "v3_analysis"


class OfflineDecompositionArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decomp = json.loads((ANALYSIS_DIR / "offline_decomposition.json").read_text(encoding="utf-8"))
        cls.per_agent = json.loads((ANALYSIS_DIR / "per_agent_ood_eval.json").read_text(encoding="utf-8"))
        cls.report = (ANALYSIS_DIR / "offline_decomposition_report.md").read_text(encoding="utf-8")

    def test_blackboard_runs_communicate_and_independent_control_has_zero_mentions(self):
        suites = self.decomp["communication_audit"]["k3_suites"]
        for key in ("n3r16_ae", "n3r16_ale", "n3r16_at", "n3r16_adrs",
                    "n12_ae", "n12_ale", "n12_at", "n12_adrs"):
            self.assertEqual(suites[key]["mode"], "blackboard")
            self.assertEqual(suites[key]["silent_runs"], 0)
            self.assertGreater(suites[key]["note_rate_pct"], 60.0)
            self.assertGreater(suites[key]["r2plus_xfam_mention_pct"], 20.0)
        for key in ("i12_ae", "i12_ale", "i12_at", "i12_adrs"):
            self.assertEqual(suites[key]["mode"], "independent")
            self.assertEqual(suites[key]["r2plus_peer_mention_pct"], 0.0)

    def test_ceiling_vs_floor_identity_holds_across_all_suites(self):
        for suite, row in self.decomp["ceiling_vs_floor_buckets"].items():
            with self.subTest(suite=suite):
                total = (row["b1_strictly_above_max"] + row["b1_tie_max_above_mean"]
                         + row["b2_between_mean_and_max"] + row["b3_le_mean"])
                self.assertEqual(total, row["n_tasks"])
                self.assertAlmostEqual(
                    row["gap_0_100_total"],
                    row["gap_0_100_up_to_max"] + row["gap_0_100_strictly_above_max"],
                    delta=0.05,
                )

    def test_per_agent_ood_coverage_and_primary_24_task_summary(self):
        self.assertEqual(len(self.per_agent["alphaevolve"]["n3r16"]), 16 * 12)
        self.assertEqual(len(self.per_agent["alphaevolve"]["n3r16_r1"]), 16 * 12)
        self.assertEqual(len(self.per_agent["alphaevolve"]["i12"]), 4 * 48)
        self.assertEqual(len(self.per_agent["adrs"]["n3r16"]), 4 * 12)
        self.assertEqual(len(self.per_agent["adrs"]["i12"]), 4 * 48)
        self.assertEqual(len(self.per_agent["alebench"]["n3r16_dkg_agents"]), 8)

        p24 = self.decomp["per_agent_ood_decomposition"]["primary_24t_pooled_0_100"]
        self.assertEqual(p24["n_tasks"], 24)
        self.assertAlmostEqual(
            p24["total_dkg_winner_vs_f3_winner"]["delta"],
            p24["dkg_avg_agent_vs_f3_winner"]["delta"] + p24["within_dkg_selection_step"]["delta"],
            delta=0.02,
        )
        self.assertIn("offline_decomposition.json", self.report)
        self.assertIn("per_agent_ood_eval.json", self.report)
        for target in ("offline_decomposition.json", "per_agent_ood_eval.json"):
            self.assertTrue((ANALYSIS_DIR / target).is_file())


if __name__ == "__main__":
    unittest.main()
