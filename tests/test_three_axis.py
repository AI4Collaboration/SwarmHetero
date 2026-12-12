"""Offline matched-budget tests. All run records below are synthetic."""

import gzip
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analysis import run_three_axis
from swarm_diversity.benchmarks.alphaevolve import ALPHAEVOLVE_16_TASKS
from swarm_diversity.config import (
    ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, CONDITIONS_BY_ID, PROMPT_POSTURES, SUITE_ID_MAP,
)

SUITES = {
    "neutral": "v3_n3_r16", "prompt_p1": "v3_n3r16_prompt_p1",
    "decode": "v3_n3r16_decode", "combined": "v3_n3r16_combined", "independent": "v3_i3_r16",
}


def _write(root, directory, records):
    path = root / directory / "runs.jsonl.gz"
    path.parent.mkdir(exist_ok=True)
    with gzip.open(path, "wt") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def _block(source, task, kind="at"):
    # Scores in log2 units for AlgoTune, raw units for AlphaEvolve, and reversed sign in Elo for ALE.
    # The old confounded prompt diagonal averages 9, but all nine controls average 3.
    values = {
        "neutral": [0, 0, 0, 6],
        "decode": [5, 5, 5, 0, 3, 1, 4, 2, 5],
        "prompt_p1": [9, 0, 0, 0, 9, 0, 0, 0, 9, 4, 4, 4, 2, 2, 2, 1, 3, 8],
        "combined": [5.5, 5.5, 5.5],
        "independent": [0, 0, 0, 1],
    }
    rows = []
    for cid, score in zip(SUITE_ID_MAP[SUITES[source]], values[source], strict=True):
        row = dict(condition_id=cid, swarm_size=3, rounds=16, total_calls=48, mode=CONDITIONS_BY_ID[cid].mode)
        if kind == "ale":
            row.update(problem_id=task, priv_performance=1000 - score)
        elif kind == "ae":
            row.update(task_name=task, sealed_valid=True, sealed_score=float(score))
        else:
            row.update(task_name=task, best_valid_ood=True, ood_speedup=2**score)
        rows.append(row)
    return rows


class ThreeAxisTests(unittest.TestCase):
    def test_crossing_and_call_budget(self):
        suites = {s: [CONDITIONS_BY_ID[c] for c in SUITE_ID_MAP[k]] for s, k in SUITES.items()}
        self.assertEqual([len(s) for s in suites.values()], [4, 18, 9, 3, 4])
        self.assertEqual(len({c.condition_id for s in suites.values() for c in s}), 38)
        for source, suite in suites.items():
            for c in suite:
                self.assertEqual((len(c.roster), c.swarm_size, c.rounds), (3, 3, 16))
                self.assertEqual(c.mode, "independent" if source == "independent" else "blackboard")
                if source not in ("decode", "combined"):
                    self.assertEqual(c.get_temperatures(), (0.4,) * 3)
                if source not in ("prompt_p1", "combined"):
                    self.assertEqual(c.get_prompt_postures(), ("",) * 3)
        self.assertEqual([c.roster for c in suites["independent"]], [c.roster for c in suites["neutral"]])

        models = ("deepseek", "kimi", "glm")
        for (kw, kp), n in {(1, 1): 9, (1, 3): 3, (3, 1): 3, (3, 3): 3}.items():
            group = [c for c in suites["prompt_p1"] if (len(set(c.roster)), len(set(c.prompt_postures))) == (kw, kp)]
            self.assertEqual(len(group), n)
            pairs = Counter(pair for c in group for pair in zip(c.roster, c.prompt_postures))
            self.assertEqual(pairs, {pair: n // 3 for pair in product(models, PROMPT_POSTURES)})
        trio = ("explore", "optimize", "audit")
        self.assertEqual(CONDITIONS_BY_ID["V3_N3R16_K3_DKG_P1_HET"].prompt_postures, trio)
        rotations = {c.prompt_postures for c in suites["prompt_p1"] if c.k_families == 3 and len(set(c.prompt_postures)) == 3}
        self.assertEqual(rotations, {trio[i:] + trio[:i] for i in range(3)})
        for n, distinct in ((9, 1), (3, 3)):
            group = [c for c in suites["decode"] + suites["neutral"] if c.k_families == 1 and len(set(c.get_temperatures())) == distinct]
            self.assertEqual(len(group), n)
            pairs = Counter(pair for c in group for pair in zip(c.roster, c.get_temperatures()))
            self.assertEqual(pairs, {pair: n // 3 for pair in product(models, (0.1, 0.4, 0.9))})

    def test_separate_native_scores_balanced_gains_and_interactions(self):
        with tempfile.TemporaryDirectory() as td:
            for source in SUITES:
                at = _block(source, ALGOTUNE_SCALE12_NAMES[0])
                if source == "neutral":
                    at[2].update(best_valid_ood=False, ood_speedup=1024)  # invalid cannot claim a speedup
                    for row in at:
                        row["emergent"] = {"k_valid_r1": 2, "k_valid_r16": 1}
                    at[-1]["emergent"]["rho_persist"] = 0.75
                _write(Path(td), f"v3_three_axis_at_{source}", at)
                _write(Path(td), f"v3_three_axis_ae_{source}", _block(source, ALPHAEVOLVE_16_TASKS[0], kind="ae"))
                _write(Path(td), f"v3_three_axis_ale_{source}", _block(source, ALE_SCALE8_TASKS[0], kind="ale"))
            result = run_three_axis(Path(td))
        for name, unit in (("AlgoTune", math.log(2)), ("AlphaEvolve", 1.0), ("ALE-Bench", -1)):
            bm = result[name]
            for axis, expected in {"weight": 6, "prompt": 1, "decoding": 5 - 5 / 3}.items():
                self.assertEqual(bm["gains"][axis]["n"], 1)
                self.assertAlmostEqual(bm["gains"][axis]["delta"], expected * unit)
            self.assertAlmostEqual(bm["weight_minus_prompt"]["delta"], 5 * unit)
            self.assertAlmostEqual(bm["weight_minus_decoding"]["delta"], (1 + 5 / 3) * unit)
            self.assertAlmostEqual(bm["direct_comparisons"]["family_vs_combined"]["delta"], 0.5 * unit)
            self.assertAlmostEqual(bm["direct_comparisons"]["combined_vs_neutral"]["delta"], 5.5 * unit)
            self.assertAlmostEqual(bm["weight_x_prompt_did"]["delta"], unit)
            self.assertAlmostEqual(bm["independent_weight"]["delta"], unit)
            self.assertAlmostEqual(bm["weight_x_board_did"]["delta"], 5 * unit)
        self.assertAlmostEqual(result["AlphaEvolve"]["recovery_rate"]["prompt"]["ratio"], 1 / 6)
        self.assertIsNone(result["ALE-Bench"]["recovery_rate"]["prompt"]["ratio"])  # undefined when delta_weight <= 0
        self.assertEqual(result["AlgoTune"]["coverage"]["neutral"]["invalid_ood"], 1)
        self.assertEqual(result["AlgoTune"]["gains"]["weight"]["rho_persist"]["delta"], 0.25)
        self.assertEqual(result["ALE-Bench"]["gains"]["weight"]["rho_persist"]["status"], "TBD")

    def test_screen_has_direct_comparisons_but_not_balanced_controls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            task = ALGOTUNE_SCALE12_NAMES[0]
            neutral = _block("neutral", task)
            neutral[0]["ood_speedup"] = 0.2
            _write(root, "v3_three_axis_at_neutral", neutral)
            _write(root, "v3_three_axis_at_decode", _block("decode", task)[:3])
            _write(root, "v3_three_axis_at_prompt_p1", _block("prompt_p1", task)[9:12])
            result = run_three_axis(root)["AlgoTune"]
            self.assertAlmostEqual(result["gains"]["weight"]["delta"], 6 * math.log(2))
            for axis, gap in (("prompt", 2), ("decoding", 1)):
                comparison = result["direct_comparisons"][f"family_vs_{axis}"]
                self.assertAlmostEqual(comparison["delta"], gap * math.log(2))
                self.assertEqual(result[f"weight_minus_{axis}"]["status"], "TBD")
            self.assertEqual(result["complete_focus_tasks"], [])

    def test_complete_blocks_and_task_paired_gaps(self):
        a, b, c = ALGOTUNE_SCALE12_NAMES[:3]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            extra = _block("neutral", b)
            extra[-1]["ood_speedup"] = 1
            _write(root, "v3_three_axis_at_neutral", _block("neutral", a) + extra)
            _write(root, "v3_three_axis_at_decode", _block("decode", a) + _block("decode", b)[:-1])
            _write(root, "v3_three_axis_at_prompt_p1",
                   _block("prompt_p1", a)[:-1] + _block("prompt_p1", b)[1:] + _block("prompt_p1", c))
            bm = run_three_axis(root)["AlgoTune"]
        self.assertEqual(bm["coverage"]["prompt_p1"]["complete_tasks"], [c])
        self.assertEqual(bm["coverage"]["prompt_p1"]["expected_runs"], 18 * 12)
        self.assertEqual(bm["complete_focus_tasks"], [a])
        self.assertEqual(bm["gains"]["prompt"]["tasks"], sorted([a, c]))
        self.assertEqual(bm["gains"]["decoding"]["tasks"], [a])
        self.assertAlmostEqual(bm["gains"]["weight"]["delta"], 3 * math.log(2))
        self.assertEqual(bm["weight_x_prompt_did"]["tasks"], [c])
        self.assertEqual(bm["weight_minus_decoding"]["tasks"], [a])
        self.assertEqual(bm["weight_minus_prompt"]["tasks"], [a])
        self.assertAlmostEqual(bm["weight_minus_prompt"]["delta"], 5 * math.log(2))
        self.assertEqual(bm["weight_x_board_did"]["status"], "TBD")

    def test_paired_inference_and_ambiguous_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [r for t in ALE_SCALE8_TASKS for r in _block("neutral", t, kind="ale")]
            _write(root, "v3_three_axis_ale_neutral", rows)
            gain = run_three_axis(root)["ALE-Bench"]["gains"]["weight"]
            self.assertEqual(gain["n"], 8)
            self.assertEqual(gain["ci95"], [-6, -6])
            self.assertLess(gain["p"], 0.05)
            _write(root, "v3_three_axis_ale_neutral", rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run_three_axis(root)
            rows[-1]["protocol"] = "different"
            _write(root, "v3_three_axis_ale_neutral", rows)
            with self.assertRaisesRegex(ValueError, "mixed protocols"):
                run_three_axis(root)

    def test_no_archived_baseline_or_incomplete_runs(self):
        task = ALGOTUNE_SCALE12_NAMES[0]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            neutral = _block("neutral", task)
            _write(root, "v3_iso_at_n3r16", neutral)
            _write(root, "v3_three_axis_at_decode", _block("decode", task) + neutral)
            neutral[0]["total_calls"] = 47
            neutral[1].pop("ood_speedup")
            neutral[2]["ood_speedup"] = float("nan")
            neutral[3]["mode"] = "independent"
            partial = _block("neutral", ALGOTUNE_SCALE12_NAMES[1])[0]
            partial["steps"] = [{"round_idx": 1, "agent_idx": 0}]
            _write(root, "v3_three_axis_at_neutral", neutral + [partial])
            result = run_three_axis(root)
        self.assertEqual(result["AlgoTune"]["coverage"]["neutral"]["excluded"], 5)
        for bm in result.values():
            for stat in (*bm["gains"].values(), bm["weight_minus_prompt"], bm["weight_minus_decoding"]):
                self.assertEqual(stat["status"], "TBD")
                self.assertIsNone(stat["delta"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
