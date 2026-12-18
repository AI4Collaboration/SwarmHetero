"""Synthetic replay checks use no Git history, network or model calls."""
import csv
import io
import unittest
from collections import Counter
from fractions import Fraction

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

script = Path(__file__).resolve().parents[1] / "scripts" / "replay_independent.py"
spec = spec_from_file_location("replay_independent", script)
replay = module_from_spec(spec)
spec.loader.exec_module(replay)


class IndependentReplayTests(unittest.TestCase):
    def setUp(self):
        # Later seats do better on dev and worse on held-out cases.
        roster = list(replay.FAMILIES) * 4
        steps = [dict(agent_idx=a, round_idx=r, model_short_id=m, code=f"{a}/{r}",
                      dev_valid=True, dev_score=a - (r - 1) / 10)
                 for r in range(1, 5) for a, m in enumerate(roster)]
        self.run_data = dict(mode="independent", swarm_size=12, rounds=4, total_calls=48,
                             roster=roster, steps=steps, best_agent_idx=11, best_round_idx=1,
                             best_model="glm", best_code="11/1", sealed_valid=True, sealed_score=0)
        self.cache = {f"task|{replay.CONDITION}|{a}":
                      dict(model=m, dev_valid=True, dev_score=a, round_idx=1, ood_score=11-a)
                      for a, m in enumerate(roster)}

    def evaluate(self):
        return replay.evaluate("ae", "AlphaEvolve", "task", self.run_data, {"ae": self.cache}, {})

    def test_all_memberships_once(self):
        _, _, trios = replay.select("ae", self.run_data)
        counts = Counter(t.roster for t in trios)
        self.assertEqual(counts, dict(DDD=4, KKK=4, GGG=4, DKG=64, KKG=24, KGG=24,
                                      DDK=24, DKK=24, DDG=24, DGG=24))
        self.assertEqual(len(set(t.members for t in trios)), 220)

    def test_equal_roster_weights_and_exact_ties(self):
        means = dict(DDD=6, KKK=0, GGG=3, DKG=3, KKG=0, KGG=2, DDK=3, DKK=3, DDG=6, DGG=5)
        self.assertEqual(replay.contrasts(means),
                         {"Pooled": 0, "vs DDD": -3, "vs KKK": 3, "vs GGG": 0,
                          "KG": -0.5, "DK": 0, "DG": 1})
        self.assertEqual(replay.midranks([1, 1, 2, 3]), [25, 25, Fraction(125, 2), Fraction(175, 2)])

    def test_dev_winners_are_frozen_even_when_held_order_reverses(self):
        result = self.evaluate()
        # Among G agents 2/5/8/11 the four trios select 8 once and 11 three times.
        self.assertEqual(result.raw["GGG"], Fraction(3, 4))
        self.assertEqual(result.dev["GGG"] + result.held["GGG"], 100)
        self.assertEqual(result.scored_trios, 220)

    def test_champion_only_is_partial_even_when_score_is_zero(self):
        self.cache.clear()
        out = io.StringIO()
        result = replay.evaluate("ae", "AlphaEvolve", "task", self.run_data, {}, {}, csv.writer(out))
        self.assertEqual((result.scored_agents, result.scored_trios), (1, 55))
        self.assertIsNone(result.held)
        self.assertIsNone(result.raw)
        for row in csv.reader(io.StringIO(out.getvalue())):
            self.assertEqual(row[10], "0" if row[6] == "11" else "")
            self.assertEqual(row[11], "")

    def test_ties_use_round_then_seat_and_flag_missing_round(self):
        self.run_data["steps"][12]["dev_score"] = 0
        del self.cache[f"task|{replay.CONDITION}|0"]["round_idx"]
        self.assertEqual(self.evaluate().inferred, 1)
        trios = replay.freeze(self.run_data["roster"], [(0,)] * 12, [2, 1, 1] + [3] * 9)
        self.assertEqual(trios[0].members, (0, 1, 2))
        self.assertEqual(trios[0].winner, 1)

    def test_bad_metadata_fails_closed(self):
        entry = self.cache[f"task|{replay.CONDITION}|2"]
        for key, bad_value in [("round_idx", 4), ("model", "kimi"), ("dev_score", -1)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Cache mismatch"):
                original = entry[key]
                entry[key] = bad_value
                self.evaluate()
            entry[key] = original
        self.run_data["sealed_score"] = 1000
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.evaluate()

    def test_no_valid_agent_has_bottom_midrank(self):
        self.cache.clear()
        for step in self.run_data["steps"]:
            if step["agent_idx"] < 3:
                step["dev_valid"] = False
        result = self.evaluate()
        self.assertEqual(result.no_valid, 1)
        self.assertEqual(replay.midranks([()] * 3 + [(1,)] * 9)[0], Fraction(25, 2))
