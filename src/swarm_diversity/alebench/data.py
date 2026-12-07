"""Official ALE-Bench problem loader, input pre-generator, and exact Human Elo Performance scorer.

Implements the exact Standings, RelativeResults, and RankPerformanceMap math from
SakanaAI/ALE-Bench (NeurIPS 2025 D&B, arXiv:2506.09050) natively without Docker.
"""

from __future__ import annotations

import csv
import json
import subprocess
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CACHE_DIR = Path("/tmp/bmk_cache/ale_bench")
HF_BASE_URL = "https://huggingface.co/datasets/SakanaAI/ALE-Bench/resolve/main"

# Exact official long-contest set from ale_bench/constants.py where non-AC private cases still count AC cases.
ALLOW_SCORE_NON_AC_PRIVATE: set[str] = {
    "ahc001", "ahc003", "ahc008", "ahc011", "ahc013", "ahc014", "ahc016", "ahc017",
    "ahc018", "ahc019", "ahc022", "ahc023", "ahc025", "ahc027", "ahc029", "ahc030",
    "ahc031", "ahc033", "ahc036", "ahc038", "ahc040", "ahc043", "ahc045", "ahc048",
    "ahc051", "awtf2025heuristic", "future-contest-2022-qual",
}

ALLOW_SCORE_NON_AC_PUBLIC: set[str] = {
    "ahc016", "ahc017", "ahc018", "ahc019", "ahc022", "ahc025", "ahc027", "ahc029",
    "ahc030", "ahc031", "ahc033", "ahc036", "ahc038", "ahc040", "ahc043", "ahc045",
}

# Official 10 ALE-Bench LITE problems (problem_ids_lite.txt)
ALE_LITE_10: list[str] = [
    "ahc008", "ahc011", "ahc015", "ahc016", "ahc024",
    "ahc025", "ahc026", "ahc027", "ahc039", "ahc046",
]

# 6 extended official ALE-Bench batch problems (TL=2.0s, diverse NP-hard domains) -> 16 tasks total
ALE_EXTENDED_6: list[str] = [
    "ahc002", "ahc006", "ahc010", "ahc021", "ahc028", "ahc041",
]

ALE_16_TASKS: list[str] = ALE_LITE_10 + ALE_EXTENDED_6


@dataclass
class RankPerfMap:
    """Exact port of ale_bench.data.RankPerformanceMap."""
    data: dict[float, int]
    sorted_keys: list[float]
    max_rank: int
    top1_perf: int

    @classmethod
    def from_csv(cls, path: Path) -> "RankPerfMap":
        raw: list[tuple[int, int]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw.append((int(row["rank"]), int(row["performance"])))
        data: dict[float, int] = {}
        for i in range(len(raw) - 1):
            rank, perf = raw[i]
            next_rank, _ = raw[i + 1]
            if rank == next_rank:
                continue
            actual_rank = float((rank + next_rank - 1) / 2)
            data[actual_rank] = perf
        data[float(raw[-1][0])] = raw[-1][1]
        keys = sorted(data.keys())
        return cls(data=data, sorted_keys=keys, max_rank=raw[-1][0], top1_perf=raw[0][1])

    def get_performance(self, rank: float) -> int:
        rank = float(rank)
        if rank in self.data:
            return self.data[rank]
        keys = self.sorted_keys
        if rank <= keys[0]:
            return self.data[keys[0]]
        if rank >= keys[-1]:
            return self.data[keys[-1]]
        lo, hi = 0, len(keys) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if rank < keys[mid]:
                hi = mid
            else:
                lo = mid
        r0, r1 = keys[lo], keys[hi]
        p0, p1 = self.data[r0], self.data[r1]
        return round(p0 + (p1 - p0) * (rank - r0) / (r1 - r0))


@dataclass
class RelativeResultsTable:
    """Exact port of ale_bench.data.RelativeResults."""
    relative_score_type: str  # "max" | "min" | "rank_max" | "rank_min"
    relative_max_score: int
    # absolute_scores[case_idx][user_idx]
    absolute_scores: list[list[int]]

    @classmethod
    def from_csv(cls, path: Path, rel_type: str, rel_max: int) -> "RelativeResultsTable":
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            hdr = next(reader)
            n_cases = len(hdr)
            cols: list[list[int]] = [[] for _ in range(n_cases)]
            for row in reader:
                if not row:
                    continue
                for j, val in enumerate(row):
                    cols[j].append(int(val))
        return cls(relative_score_type=rel_type, relative_max_score=rel_max, absolute_scores=cols)

    def recalculate_relative_score(self, new_scores: list[int]) -> tuple[int, list[int], list[int]]:
        assert len(new_scores) == len(self.absolute_scores), (
            f"Expected {len(self.absolute_scores)} private scores, got {len(new_scores)}"
        )
        n_users = len(self.absolute_scores[0])
        existing_totals = [0] * n_users
        new_case_rel: list[int] = []
        rtype = self.relative_score_type
        rmax = self.relative_max_score

        for new_s, existing in zip(new_scores, self.absolute_scores):
            case_scores = [*existing, (-1 if new_s < 0 else new_s)]
            rel_list: list[int] = []
            if rtype == "max":
                valid = [s for s in case_scores if s >= 0]
                best = max(valid) if valid else 0
                for us in case_scores:
                    if us <= 0 or best <= 0:
                        rel_list.append(0)
                    else:
                        q, rem = divmod(rmax * us, best)
                        rel_list.append(q + (1 if rem * 2 >= best else 0))
            elif rtype == "min":
                valid = [s for s in case_scores if s > 0]
                best = min(valid) if valid else 0
                for us in case_scores:
                    if us <= 0 or best <= 0:
                        rel_list.append(0)
                    else:
                        q, rem = divmod(rmax * best, us)
                        rel_list.append(q + (1 if rem * 2 >= us else 0))
            elif rtype in ("rank_max", "rank_min"):
                counts = Counter(s for s in case_scores if s >= 0)
                n_sub = len(case_scores)
                n_lose = 0
                rel_by_abs: dict[int, int] = {}
                for abs_s in sorted(counts.keys(), reverse=(rtype == "rank_max")):
                    n_tie = counts[abs_s] - 1
                    rel_by_abs[abs_s] = round(rmax * (1.0 - (n_lose + n_tie / 2.0) / n_sub))
                    n_lose += counts[abs_s]
                rel_list = [rel_by_abs[us] if us >= 0 else 0 for us in case_scores]
            else:
                raise ValueError(f"Unknown relative_score_type: {rtype}")

            new_case_rel.append(rel_list[-1])
            for u_idx in range(n_users):
                existing_totals[u_idx] += rel_list[u_idx]

        new_overall = sum(new_case_rel)
        all_sorted = sorted([*existing_totals, new_overall], reverse=True)
        return new_overall, new_case_rel, all_sorted


@dataclass
class ALEStandings:
    """Exact port of ale_bench.data.Standings."""
    score_rank_list: list[tuple[int, int, int]]
    top1_score: int
    median_score: int
    n_humans: int
    relative_results: RelativeResultsTable | None

    @classmethod
    def from_files(cls, standings_csv: Path, rel_csv: Path | None, rel_type: str | None, rel_max: int | None) -> "ALEStandings":
        rows: list[tuple[int, int]] = []
        with open(standings_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append((int(row["rank"]), int(row["score"])))
        srl: list[tuple[int, int, int]] = []
        r_start = rows[0][0]
        for i in range(1, len(rows)):
            sc = rows[i - 1][1]
            nr, nsc = rows[i]
            if sc == nsc:
                continue
            srl.append((sc, r_start, nr - 1))
            r_start = nr
        srl.append((rows[-1][1], rows[-1][0], rows[-1][0]))

        nonzero_scores = [sc for _, sc in rows if sc > 0]
        top1 = nonzero_scores[0] if nonzero_scores else 1
        med = nonzero_scores[len(nonzero_scores) // 2] if nonzero_scores else 1
        rel_tbl = (
            RelativeResultsTable.from_csv(rel_csv, rel_type or "max", int(rel_max or 10**9))
            if (rel_csv is not None and rel_csv.exists())
            else None
        )
        return cls(
            score_rank_list=srl,
            top1_score=top1,
            median_score=med,
            n_humans=rows[-1][0],
            relative_results=rel_tbl,
        )

    def get_rank_and_score(
        self,
        case_scores: list[int],
        case_ac: list[bool],
        allow_score_non_ac: bool,
    ) -> tuple[int, float, int]:
        """Return (rank, perf_rank, overall_score) matching ALE-Bench exactly."""
        all_ac = all(case_ac)
        if self.relative_results is not None:
            if (not allow_score_non_ac) and (not all_ac):
                last_r = self.score_rank_list[-1][1]
                return last_r, float(last_r), 0
            abs_in = [sc if ok else -1 for sc, ok in zip(case_scores, case_ac)]
            new_rel, _, all_rel = self.relative_results.recalculate_relative_score(abs_in)
            if new_rel == 0:
                last_r = self.score_rank_list[-1][1]
                return last_r, float(last_r), 0
            new_rank = 1
            tie_add = 0.0
            for s in all_rel:
                if new_rel > s:
                    break
                if new_rel == s:
                    tie_add += 0.5
                else:
                    new_rank += 1
            return new_rank, float(new_rank) + max(tie_add - 1.0, 0.0), new_rel

        if (not allow_score_non_ac) and (not all_ac):
            overall = 0
        else:
            overall = sum(sc for sc, ok in zip(case_scores, case_ac) if ok)

        if overall <= 0:
            last_r = self.score_rank_list[-1][1]
            return last_r, float(last_r), 0
        for sc, r_lo, r_hi in self.score_rank_list:
            if overall > sc:
                return r_lo, float(r_lo), overall
            if overall == sc:
                return r_lo, float((r_lo + r_hi) / 2.0), overall
        last_r = self.score_rank_list[-1][1]
        return last_r, float(last_r), overall


@dataclass
class ALEProblem:
    problem_id: str
    is_lite: bool
    title: str
    problem_type: Literal["batch", "reactive"]
    score_type: Literal["maximize", "minimize"]
    time_limit: float
    memory_limit: int
    statement_en: str
    example_input: str
    example_output: str
    tester_bin: Path
    vis_bin: Path | None
    pub_case_files: list[Path]
    priv_case_files: list[Path]
    standings: ALEStandings
    rank_perf: RankPerfMap
    allow_non_ac_public: bool
    allow_non_ac_private: bool


def _ensure_cases_generated(gen_bin: Path, seeds: list[int], out_dir: Path) -> list[Path]:
    expected = [out_dir / f"{i:04d}.txt" for i in range(len(seeds))]
    if all(p.exists() and p.stat().st_size > 0 for p in expected):
        return expected
    out_dir.mkdir(parents=True, exist_ok=True)
    parent = out_dir.parent
    seeds_file = out_dir / "seeds.txt"
    seeds_file.write_text("\n".join(str(s) for s in seeds) + "\n", encoding="utf-8")
    # AtCoder gen writes to ./in/ relative to cwd
    work_dir = out_dir / "_gen_tmp"
    work_dir.mkdir(exist_ok=True)
    res = subprocess.run(
        [str(gen_bin.resolve()), str(seeds_file.resolve())],
        cwd=work_dir,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gen failed for {gen_bin}: {res.stderr[-300:]}")
    in_dir = work_dir / "in"
    gen_files = sorted(in_dir.glob("*.txt"))
    if len(gen_files) != len(seeds):
        raise RuntimeError(f"Expected {len(seeds)} generated inputs, found {len(gen_files)}")
    for idx, gf in enumerate(gen_files):
        gf.rename(out_dir / f"{idx:04d}.txt")
    try:
        in_dir.rmdir()
        work_dir.rmdir()
    except OSError:
        pass
    return expected


def load_ale_problem(problem_id: str) -> ALEProblem:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdir = CACHE_DIR / problem_id
    if not (pdir / "data.json").exists():
        zpath = CACHE_DIR / f"{problem_id}.zip"
        urllib.request.urlretrieve(f"{HF_BASE_URL}/{problem_id}.zip", zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(CACHE_DIR)
        zpath.unlink(missing_ok=True)

    tools_dir = pdir / "tools"
    gen_bin = (tools_dir / "target/release/gen").resolve()
    tester_bin = (tools_dir / "target/release/tester").resolve()
    vis_cand = (tools_dir / "target/release/vis").resolve()
    if not gen_bin.exists() or not tester_bin.exists():
        res = subprocess.run(["cargo", "build", "--release"], cwd=tools_dir, capture_output=True, text=True, timeout=240)
        if res.returncode != 0:
            raise RuntimeError(f"cargo build failed for {problem_id}: {res.stderr[-300:]}")

    d = json.loads((pdir / "data.json").read_text(encoding="utf-8"))
    meta = d["metadata"]
    cons = d["constraints"]
    pub_seeds = list(d["seeds"]["public_lite"])
    priv_seeds = list(d["seeds"]["private_lite"])

    pub_files = _ensure_cases_generated(gen_bin, pub_seeds, pdir / "cases_pub_lite")
    priv_files = _ensure_cases_generated(gen_bin, priv_seeds, pdir / "cases_priv_lite")

    rel_csv = pdir / "relative_results_lite.csv"
    standings = ALEStandings.from_files(
        standings_csv=pdir / "standings_scores_lite.csv",
        rel_csv=rel_csv if rel_csv.exists() else None,
        rel_type=meta.get("relative_score_type"),
        rel_max=meta.get("relative_max_score"),
    )
    rank_perf = RankPerfMap.from_csv(pdir / "performance.csv")

    ex_in = (pdir / "example_input.txt").read_text(encoding="utf-8")[:1500] if (pdir / "example_input.txt").exists() else ""
    ex_out = (pdir / "example_output.txt").read_text(encoding="utf-8")[:1000] if (pdir / "example_output.txt").exists() else ""
    stmt = (pdir / "statement_en.md").read_text(encoding="utf-8")

    return ALEProblem(
        problem_id=problem_id,
        is_lite=problem_id in ALE_LITE_10,
        title=str(meta.get("title", problem_id)),
        problem_type=meta["problem_type"],
        score_type=meta["score_type"],
        time_limit=float(cons["time_limit"]),
        memory_limit=int(cons["memory_limit"]),
        statement_en=stmt,
        example_input=ex_in,
        example_output=ex_out,
        tester_bin=tester_bin,
        vis_bin=vis_cand if vis_cand.exists() else None,
        pub_case_files=pub_files,
        priv_case_files=priv_files,
        standings=standings,
        rank_perf=rank_perf,
        allow_non_ac_public=problem_id in ALLOW_SCORE_NON_AC_PUBLIC,
        allow_non_ac_private=problem_id in ALLOW_SCORE_NON_AC_PRIVATE,
    )
