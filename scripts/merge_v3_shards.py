#!/usr/bin/env python3
"""Merge, deduplicate (preferring zero-error records), and verify completeness across all V3 Full-Harness D/K/G shards."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.adrs.evaluator import ADRS_4_TASKS
from swarm_diversity.alphaevolve.evaluator import ALPHAEVOLVE_16_TASKS
from swarm_diversity.config import (
    ALE_25_FAST_TASKS,
    ALE_SCALE8_TASKS,
    ALGOTUNE_55_TASKS,
    ALGOTUNE_SCALE12_NAMES,
    REPO_ROOT,
    V3_N3_IDS,
    V3_N6_IDS,
    V3_N12_IDS,
    V3_N18_IDS,
    V3_SCALE_IDS,
)

SHARED_V3 = Path("/cursor/stores/user/swarmhetero_v3_shards")
LOCAL_V3 = REPO_ROOT / "results/v3_shards"


def _iter_jsonl(path: Path):
    try:
        if not path.exists():
            return
    except OSError:
        return
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
    except OSError:
        return


def _err_count(rec: dict[str, Any]) -> int:
    return sum(
        1 for s in rec.get("steps", [])
        if s.get("finish_reason") in ("error", "http_error")
        or (s.get("completion_tokens", 0) == 0 and s.get("estimated_usd", 0.0) == 0.0)
    )


def merge_dataset(
    name: str,
    sources: list[Path],
    out_gz: Path,
    task_key: str,
    expected_tasks: list[str],
    expected_cids: list[str],
) -> tuple[int, int, int]:
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    exp_t, exp_c = set(expected_tasks), set(expected_cids)
    for src in sources:
        for rec in _iter_jsonl(src):
            cid, tk = rec.get("condition_id"), rec.get(task_key)
            if cid in exp_c and tk in exp_t:
                prev = dedup.get((cid, tk))
                if prev is None or _err_count(rec) < _err_count(prev):
                    dedup[(cid, tk)] = rec

    matched = [(c, t) for t in expected_tasks for c in expected_cids if (c, t) in dedup]
    missing = [(c, t) for t in expected_tasks for c in expected_cids if (c, t) not in dedup]
    expected_n = len(expected_tasks) * len(expected_cids)
    heavy_err = sum(1 for r in dedup.values() if _err_count(r) >= max(1, len(r.get("steps", [])) // 2))

    if dedup:
        out_gz.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=6) as f:
            for k in sorted(dedup.keys()):
                f.write(json.dumps(dedup[k]) + "\n")

    st = "COMPLETE" if len(matched) == expected_n else f"INCOMPLETE ({len(missing)} miss)"
    print(f"  [{st:22s}] {name:24s}: {len(matched):4d}/{expected_n:4d} (heavy_err={heavy_err:2d}) -> {out_gz.relative_to(REPO_ROOT)}")
    return len(matched), expected_n, heavy_err


def main() -> None:
    def _both(glob_names: list[str]) -> list[Path]:
        out: list[Path] = []
        for fn in glob_names:
            out.append(LOCAL_V3 / fn)
            out.append(SHARED_V3 / fn)
        return out

    specs = [
        ("V3 ADRS N=3", [REPO_ROOT / "results/v3_adrs_n3/runs.jsonl", REPO_ROOT / "results/v3_adrs_n3/runs.jsonl.gz"] + _both(["v3_adrs_n3.jsonl.gz"]),
         REPO_ROOT / "results/v3_adrs_n3/runs.jsonl.gz", "task_name", list(ADRS_4_TASKS), list(V3_N3_IDS)),
        ("V3 AlphaEvolve N=3", [REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl", REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl.gz"] + _both(["v3_ae_n3.jsonl.gz"]),
         REPO_ROOT / "results/v3_alphaevolve_n3/runs.jsonl.gz", "task_name", list(ALPHAEVOLVE_16_TASKS), list(V3_N3_IDS)),
        ("V3 AlgoTune-55 N=3", [REPO_ROOT / "results/v3_algotune_n3/runs.jsonl", REPO_ROOT / "results/v3_algotune_n3/runs.jsonl.gz"] + _both([f"v3_at_n3_s{i}.jsonl.gz" for i in (1, 2, 3, 4)]),
         REPO_ROOT / "results/v3_algotune_n3/runs.jsonl.gz", "task_name", [t.name for t in ALGOTUNE_55_TASKS], list(V3_N3_IDS)),
        ("V3 ALE-Bench-25 N=3", [REPO_ROOT / "results/v3_alebench_n3/runs.jsonl", REPO_ROOT / "results/v3_alebench_n3/runs.jsonl.gz"] + _both([f"v3_ale_n3_s{i}.jsonl.gz" for i in (1, 2, 3)]),
         REPO_ROOT / "results/v3_alebench_n3/runs.jsonl.gz", "problem_id", list(ALE_25_FAST_TASKS), list(V3_N3_IDS)),
        ("V3 ADRS Scale (N=6,12)", [REPO_ROOT / "results/v3_adrs_scale/runs.jsonl", REPO_ROOT / "results/v3_adrs_scale/runs.jsonl.gz"] + _both(["v3_adrs_scale.jsonl.gz"]),
         REPO_ROOT / "results/v3_adrs_scale/runs.jsonl.gz", "task_name", list(ADRS_4_TASKS), list(V3_SCALE_IDS)),
        ("V3 AE Scale (N=6,12)", [REPO_ROOT / "results/v3_alphaevolve_scale/runs.jsonl", REPO_ROOT / "results/v3_alphaevolve_scale/runs.jsonl.gz"] + _both(["v3_ae_scale_s1.jsonl.gz", "v3_ae_scale_s2.jsonl.gz"]),
         REPO_ROOT / "results/v3_alphaevolve_scale/runs.jsonl.gz", "task_name", list(ALPHAEVOLVE_16_TASKS), list(V3_SCALE_IDS)),
        ("V3 AlgoTune Scale(6,12)", [REPO_ROOT / "results/v3_algotune_scale/runs.jsonl", REPO_ROOT / "results/v3_algotune_scale/runs.jsonl.gz"] + _both(["v3_at_scale_s1.jsonl.gz", "v3_at_scale_s2.jsonl.gz"]),
         REPO_ROOT / "results/v3_algotune_scale/runs.jsonl.gz", "task_name", list(ALGOTUNE_SCALE12_NAMES), list(V3_SCALE_IDS)),
        ("V3 ALE Scale (N=6,12)", [REPO_ROOT / "results/v3_alebench_scale/runs.jsonl", REPO_ROOT / "results/v3_alebench_scale/runs.jsonl.gz"] + _both(["v3_ale_scale_s1.jsonl.gz", "v3_ale_scale_s2.jsonl.gz"]),
         REPO_ROOT / "results/v3_alebench_scale/runs.jsonl.gz", "problem_id", list(ALE_SCALE8_TASKS), list(V3_SCALE_IDS)),
        ("V3 ADRS+AE Ultra (N=18)", [REPO_ROOT / "results/v3_openended_n18/runs.jsonl", REPO_ROOT / "results/v3_openended_n18/runs.jsonl.gz"] + _both(["v3_adrs_n18.jsonl.gz", "v3_ae_n18_s1.jsonl.gz", "v3_ae_n18_s2.jsonl.gz"]),
         REPO_ROOT / "results/v3_openended_n18/runs.jsonl.gz", "task_name", list(ADRS_4_TASKS) + list(ALPHAEVOLVE_16_TASKS), list(V3_N18_IDS)),
    ]
    print("=== SwarmHetero V3 Full-Harness (D/K/G) Completeness Audit ===")
    tot_d, tot_e, tot_h = 0, 0, 0
    for s in specs:
        d, e, h = merge_dataset(*s)
        tot_d += d; tot_e += e; tot_h += h
    print(f"TOTAL V3 COVERAGE: {tot_d}/{tot_e} ({100.0*tot_d/max(tot_e,1):.1f}%) | heavy_err_runs={tot_h}")


if __name__ == "__main__":
    main()
