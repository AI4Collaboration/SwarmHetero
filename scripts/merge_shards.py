#!/usr/bin/env python3
"""Merge, deduplicate, and verify rectangular completeness across all distributed SwarmHetero shards."""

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
    SWARM_N4_FREE_IDS,
    SWARM_N4_IDS,
    SWARM_N16_IDS,
)

SHARED_SHARDS = Path("/cursor/stores/user/swarmhetero_shards")
LOCAL_SHARDS = REPO_ROOT / "results/shards"


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue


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
) -> tuple[int, int]:
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for src in sources:
        for rec in _iter_jsonl(src):
            cid = rec.get("condition_id")
            tk = rec.get(task_key)
            if cid and tk:
                prev = dedup.get((cid, tk))
                if prev is None or _err_count(rec) < _err_count(prev) or (
                    _err_count(rec) == _err_count(prev) and rec.get("total_usd", 0.0) > prev.get("total_usd", 0.0)
                ):
                    dedup[(cid, tk)] = rec

    matched = [(c, t) for t in expected_tasks for c in expected_cids if (c, t) in dedup]
    missing = [(c, t) for t in expected_tasks for c in expected_cids if (c, t) not in dedup]
    expected_n = len(expected_tasks) * len(expected_cids)

    if dedup:
        out_gz.parent.mkdir(parents=True, exist_ok=True)
        rows = [dedup[k] for k in sorted(dedup.keys())]
        with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=6) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    status = "COMPLETE" if len(matched) == expected_n else f"INCOMPLETE ({len(missing)} missing)"
    print(f"  [{status:24s}] {name:22s}: {len(matched):4d}/{expected_n:4d} (total saved={len(dedup):4d}) -> {out_gz.relative_to(REPO_ROOT)}")
    if missing and len(missing) <= 12:
        print(f"      missing: {missing}")
    return len(matched), expected_n


def main() -> None:
    specs = [
        (
            "ADRS N=4",
            [REPO_ROOT / "results/adrs_swarm/runs.jsonl", REPO_ROOT / "results/adrs_swarm/runs.jsonl.gz"],
            REPO_ROOT / "results/adrs_swarm/runs.jsonl.gz",
            "task_name",
            list(ADRS_4_TASKS),
            list(SWARM_N4_IDS),
        ),
        (
            "AlphaEvolve N=4",
            [REPO_ROOT / "results/alphaevolve_swarm/runs.jsonl", REPO_ROOT / "results/alphaevolve_swarm/runs.jsonl.gz"],
            REPO_ROOT / "results/alphaevolve_swarm/runs.jsonl.gz",
            "task_name",
            list(ALPHAEVOLVE_16_TASKS),
            list(SWARM_N4_FREE_IDS),
        ),
        (
            "AlgoTune-55 N=4",
            [
                REPO_ROOT / "results/algotune_swarm/runs.jsonl",
                REPO_ROOT / "results/algotune_swarm/runs.jsonl.gz",
                *[LOCAL_SHARDS / f"algotune_shard{i}.jsonl.gz" for i in (1, 2, 3, 4)],
                *[SHARED_SHARDS / f"algotune_shard{i}.jsonl.gz" for i in (1, 2, 3, 4)],
            ],
            REPO_ROOT / "results/algotune_swarm/runs.jsonl.gz",
            "task_name",
            [t.name for t in ALGOTUNE_55_TASKS],
            list(SWARM_N4_FREE_IDS),
        ),
        (
            "ALE-Bench-25 N=4",
            [
                REPO_ROOT / "results/alebench_swarm/runs.jsonl",
                REPO_ROOT / "results/alebench_swarm/runs.jsonl.gz",
                LOCAL_SHARDS / "alebench_shard1.jsonl.gz",
                LOCAL_SHARDS / "alebench_shard2.jsonl.gz",
                SHARED_SHARDS / "alebench_shard1.jsonl.gz",
                SHARED_SHARDS / "alebench_shard2.jsonl.gz",
            ],
            REPO_ROOT / "results/alebench_swarm/runs.jsonl.gz",
            "problem_id",
            list(ALE_25_FAST_TASKS),
            list(SWARM_N4_FREE_IDS),
        ),
        (
            "ADRS N=16",
            [REPO_ROOT / "results/adrs_n16/runs.jsonl", REPO_ROOT / "results/adrs_n16/runs.jsonl.gz"],
            REPO_ROOT / "results/adrs_n16/runs.jsonl.gz",
            "task_name",
            list(ADRS_4_TASKS),
            list(SWARM_N16_IDS),
        ),
        (
            "AlphaEvolve N=16",
            [
                REPO_ROOT / "results/alphaevolve_n16/runs.jsonl",
                REPO_ROOT / "results/alphaevolve_n16/runs.jsonl.gz",
                LOCAL_SHARDS / "alphaevolve_n16.jsonl.gz",
                SHARED_SHARDS / "alphaevolve_n16.jsonl.gz",
                *[LOCAL_SHARDS / f"ae_n16_s{i}.jsonl.gz" for i in (1, 2)],
                *[SHARED_SHARDS / f"ae_n16_s{i}.jsonl.gz" for i in (1, 2)],
            ],
            REPO_ROOT / "results/alphaevolve_n16/runs.jsonl.gz",
            "task_name",
            list(ALPHAEVOLVE_16_TASKS),
            list(SWARM_N16_IDS),
        ),
        (
            "AlgoTune-12 N=16",
            [
                REPO_ROOT / "results/algotune_n16/runs.jsonl",
                REPO_ROOT / "results/algotune_n16/runs.jsonl.gz",
                LOCAL_SHARDS / "algotune_n16.jsonl.gz",
                SHARED_SHARDS / "algotune_n16.jsonl.gz",
            ],
            REPO_ROOT / "results/algotune_n16/runs.jsonl.gz",
            "task_name",
            list(ALGOTUNE_SCALE12_NAMES),
            list(SWARM_N16_IDS),
        ),
        (
            "ALE-Bench-8 N=16",
            [
                REPO_ROOT / "results/alebench_n16/runs.jsonl",
                REPO_ROOT / "results/alebench_n16/runs.jsonl.gz",
                LOCAL_SHARDS / "alebench_n16.jsonl.gz",
                SHARED_SHARDS / "alebench_n16.jsonl.gz",
                *[LOCAL_SHARDS / f"ale_n16_s{i}.jsonl.gz" for i in (1, 2)],
                *[SHARED_SHARDS / f"ale_n16_s{i}.jsonl.gz" for i in (1, 2)],
            ],
            REPO_ROOT / "results/alebench_n16/runs.jsonl.gz",
            "problem_id",
            list(ALE_SCALE8_TASKS),
            list(SWARM_N16_IDS),
        ),
    ]
    print("=== SwarmHetero Distributed Shard Completeness Audit ===")
    tot_done, tot_exp = 0, 0
    for s in specs:
        d, e = merge_dataset(*s)
        tot_done += d
        tot_exp += e
    print(f"TOTAL RECTANGULAR COVERAGE: {tot_done}/{tot_exp} ({100.0*tot_done/max(tot_exp,1):.1f}%)")


if __name__ == "__main__":
    main()
