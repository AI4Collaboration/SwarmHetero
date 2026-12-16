"""Offline tests for the 9-agent (T0/T1/T2) de-risking presets, per-agent OOD, and run_decomp."""

import asyncio
import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.analysis import run_decomp
from swarm_diversity.archive import summary
from swarm_diversity.config import (
    ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, ALPHAEVOLVE_16_TASKS, CONDITIONS_BY_ID, MODELS,
)
from swarm_diversity.plan import PRIMARY_FOCUSED_BENCHMARKS, studies
from swarm_diversity.swarm import OpenEndedAdapter


def _write(root: Path, directory: str, records: list[dict]) -> None:
    path = root / directory / "runs.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


class DecompPresetAndAnalysisTests(unittest.TestCase):
    def test_live_prices_and_decomp_presets(self):
        self.assertEqual((MODELS["deepseek"].input_usd_per_m, MODELS["deepseek"].output_usd_per_m, MODELS["deepseek"].max_tokens), (0.30, 1.20, 65536))
        self.assertEqual((MODELS["kimi"].input_usd_per_m, MODELS["kimi"].output_usd_per_m, MODELS["kimi"].max_tokens), (2.00, 10.00, 65536))
        self.assertEqual((MODELS["glm"].input_usd_per_m, MODELS["glm"].output_usd_per_m, MODELS["glm"].max_tokens), (0.15, 0.50, 65536))
        self.assertEqual(set(MODELS), {"deepseek", "kimi", "glm"})

        def slots(preset: str, bms=PRIMARY_FOCUSED_BENCHMARKS):
            return {
                (s.name, task, s.condition(task, cid))
                for s in studies(preset, bms)
                for task in s.tasks
                for cid in s.conditions
            }

        gate1_ale = slots("decomp", ("alebench",))
        full_ale = slots("decomp_full", ("alebench",))
        self.assertEqual(len(gate1_ale), 8 * 5)   # 40 runs = 1,920 calls
        self.assertEqual(len(full_ale), 8 * 9)    # 72 runs = 3,456 calls
        self.assertTrue(gate1_ale < full_ale)
        # Shared neutral/independent directories mean screen reuses Gate 1 / decomp_full work.
        self.assertEqual(len(slots("decomp_full") & slots("screen")), 24 * 4)

        # Verify the 3 DKG rooms cover all 3 cyclic slot rotations on every task.
        dkg_rosters = {
            CONDITIONS_BY_ID[c].roster
            for c in ("V3_N3R16_K3_DKG", "V3_N3R16_K3_DKG_REP1", "V3_N3R16_K3_DKG_REP2")
        }
        self.assertEqual(
            dkg_rosters,
            {("deepseek", "kimi", "glm"), ("kimi", "glm", "deepseek"), ("glm", "deepseek", "kimi")},
        )

    def test_openended_finalize_deduplicates_per_agent_ood_and_survives_summary(self):
        eval_calls = []

        def fake_eval(task, code, sealed):
            eval_calls.append((code, sealed))
            val = float(int(code.split("=")[1]))
            return True, val, val * 10.0, 0.01, ""

        ad = OpenEndedAdapter("alphaevolve", "toy", "math", "spec", "sys", "x", fake_eval)
        cond = CONDITIONS_BY_ID["V3_N3R16_K3_DKG"]
        steps = [
            {"round_idx": 1, "agent_idx": 0, "model_short_id": "deepseek", "code": "x=2", "dev_valid": True, "dev_score": 2.0, "estimated_usd": 0.0},
            {"round_idx": 1, "agent_idx": 1, "model_short_id": "kimi", "code": "x=5", "dev_valid": True, "dev_score": 5.0, "estimated_usd": 0.0},
            {"round_idx": 1, "agent_idx": 2, "model_short_id": "glm", "code": "x=5", "dev_valid": True, "dev_score": 5.0, "estimated_usd": 0.0},
        ]
        rec = asyncio.run(ad.finalize(cond, steps, steps[1], {}, 0.1))
        # Winner code "x=5" is shared by agents 1 and 2, so only 2 distinct sealed evals run.
        self.assertEqual(len(eval_calls), 2)
        self.assertEqual([e["ood_score"] for e in rec["per_agent_ood"]], [20.0, 50.0, 50.0])
        row = summary(rec)
        self.assertNotIn("steps", row)
        self.assertEqual(row["per_agent_ood"], rec["per_agent_ood"])

    def test_run_decomp_exact_27_triplets_9agent_pools_and_gate1_tbd(self):
        # Construct deterministic synthetic ALE-Bench records where selection strictly uses dev_rank.
        pid = ALE_SCALE8_TASKS[0]

        def make_rec(cid: str, room_elo: int, agent_specs: list[tuple[str, float, int]]):
            return {
                "problem_id": pid, "condition_id": cid, "swarm_size": 3, "rounds": 16,
                "total_calls": 48, "mode": CONDITIONS_BY_ID[cid].mode, "priv_performance": room_elo,
                "per_agent_ood": [
                    {
                        "agent_idx": i, "model": m, "dev_valid": True,
                        "dev_rank": [1, 5, dev], "round_idx": 16, "ood_valid": True, "ood_score": elo,
                    }
                    for i, (m, dev, elo) in enumerate(agent_specs)
                ],
            }

        # T0 isolated: D agents have dev=10 -> ood=100; K agents have dev=20 -> ood=200; G agents have dev=30 -> ood=300.
        # Exact C1 = mean(100, 200, 300) = 200; every one of the 27 (D,K,G) triplets picks G (dev=30 -> ood=300), so C2 = 300!
        # P0 = 300.
        t0 = [
            make_rec("V3_I3R16_K1_D3", 100, [("deepseek", 10, 100)] * 3),
            make_rec("V3_I3R16_K1_K3", 200, [("kimi", 20, 200)] * 3),
            make_rec("V3_I3R16_K1_G3", 300, [("glm", 30, 300)] * 3),
        ]
        # T1 siloed: D3=120, K3=210, G3=270 (C3 = 200; P1 picks G dev=28 -> 270).
        t1 = [
            make_rec("V3_N3R16_K1_D3", 120, [("deepseek", 12, 120)] * 3),
            make_rec("V3_N3R16_K1_K3", 210, [("kimi", 21, 210)] * 3),
            make_rec("V3_N3R16_K1_G3", 270, [("glm", 28, 270)] * 3),
        ]
        # T2 mixed: 3 rooms with scores 400, 420, 440 -> C4 = 420; P2 picks dev=45 -> 440.
        t2_0 = make_rec("V3_N3R16_K3_DKG", 400, [("deepseek", 35, 380), ("kimi", 38, 390), ("glm", 40, 400)])
        t2_1 = make_rec("V3_N3R16_K3_DKG_REP1", 420, [("kimi", 41, 410), ("glm", 42, 420), ("deepseek", 39, 400)])
        t2_2 = make_rec("V3_N3R16_K3_DKG_REP2", 440, [("glm", 45, 440), ("deepseek", 43, 420), ("kimi", 44, 430)])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # First test Gate 1 partial stage (T0 + DKG + DKG_REP1 only, no T1 or REP2):
            _write(root, "v3_three_axis_ale_independent", t0)
            _write(root, "v3_three_axis_ale_neutral", [t2_0])
            _write(root, "v3_three_axis_ale_dkg_reps", [t2_1])
            g1 = run_decomp(root)["ALE-Bench"]
            self.assertEqual(g1["t2_replicates_per_task"], {pid: 2})
            self.assertAlmostEqual(g1["room_48call_2x2"]["pure_selection_c2_minus_c1"]["delta"], 100.0)
            self.assertAlmostEqual(g1["room_48call_2x2"]["cross_family_comm_c4_minus_c2"]["delta"], 110.0)  # 410 - 300
            self.assertEqual(g1["room_48call_2x2"]["total_swarm_gap_c4_minus_c3"]["status"], "TBD")
            self.assertEqual(g1["pool_144call_9agent"]["cross_vs_intra_comm_p2_minus_p1"]["status"], "TBD")

            # Now complete full 9-agent decomp_full (add T1 + REP2):
            _write(root, "v3_three_axis_ale_neutral", t1 + [t2_0])
            _write(root, "v3_three_axis_ale_dkg_reps", [t2_1, t2_2])
            full = run_decomp(root)["ALE-Bench"]
            r48 = full["room_48call_2x2"]
            self.assertAlmostEqual(r48["pure_selection_c2_minus_c1"]["delta"], 100.0)
            self.assertAlmostEqual(r48["intra_family_comm_c3_minus_c1"]["delta"], 0.0)
            self.assertAlmostEqual(r48["cross_family_comm_c4_minus_c2"]["delta"], 120.0)
            self.assertAlmostEqual(r48["total_swarm_gap_c4_minus_c3"]["delta"], 220.0)
            self.assertAlmostEqual(r48["did_interaction"]["delta"], 120.0)
            p144 = full["pool_144call_9agent"]
            self.assertAlmostEqual(p144["cross_vs_intra_comm_p2_minus_p1"]["delta"], 170.0)  # 440 - 270
            self.assertAlmostEqual(p144["intra_comm_p1_minus_p0"]["delta"], -30.0)           # 270 - 300
            self.assertAlmostEqual(p144["cross_comm_p2_minus_p0"]["delta"], 140.0)           # 440 - 300
            # Per-family single-agent lift: DeepSeek avg in T2 = (380+400+420)/3 = 400 vs T1 D3=120 -> +280
            self.assertAlmostEqual(full["per_family_48call_lift"]["deepseek"]["vs_t1_room_winner"]["delta"], 280.0)
            self.assertAlmostEqual(full["per_family_48call_lift"]["deepseek"]["vs_t0_solo_agent"]["delta"], 300.0)

        # Also check AlgoTune log-speedup invalid=1x handling in run_decomp
        task_at = ALGOTUNE_SCALE12_NAMES[0]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t0_at = [
                {
                    "task_name": task_at, "condition_id": cid, "swarm_size": 3, "rounds": 16, "total_calls": 48,
                    "mode": "independent", "best_valid_ood": True, "ood_speedup": float(sp),
                    "per_agent_ood": [
                        {"agent_idx": i, "model": CONDITIONS_BY_ID[cid].roster[0], "dev_valid": True,
                         "dev_score": float(sp), "round_idx": 16, "ood_valid": valid, "ood_score": float(sp)}
                        for i in range(3)
                    ],
                }
                for cid, sp, valid in (("V3_I3R16_K1_D3", 2, True), ("V3_I3R16_K1_K3", 4, True), ("V3_I3R16_K1_G3", 8, False))
            ]
            t0_at[2]["best_valid_ood"] = False
            _write(root, "v3_three_axis_at_independent", t0_at)
            at_res = run_decomp(root)["AlgoTune"]["room_48call_2x2"]["pure_selection_c2_minus_c1"]
            # G has highest dev=8 so all 27 triplets pick G, whose invalid OOD falls back to ln(1)=0 vs C1=(ln2+ln4+0)/3=ln2.
            self.assertAlmostEqual(at_res["delta"], -math.log(2.0))


if __name__ == "__main__":
    unittest.main()
