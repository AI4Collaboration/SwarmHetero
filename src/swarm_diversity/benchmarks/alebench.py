"""ALE-Bench (AtCoder Heuristic Contest C++20): data loader, Rust judge, exact Human Elo math, & SwarmAdapter."""

from __future__ import annotations

import asyncio
import csv
import fcntl
import hashlib
import json
import os
import queue
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from swarm_diversity.client import LLMResponse
from swarm_diversity.config import ConditionSpec
from swarm_diversity.fork_eval import fast_temp_dir
from swarm_diversity.swarm import (
    EvaluationFlights, best_steps_by_agent, candidate_env, eval_unique_async,
    extract_cpp_features, parse_swarm_metadata,
)

CACHE_DIR = Path("/tmp/bmk_cache/ale_bench")
HF_BASE_URL = "https://huggingface.co/datasets/SakanaAI/ALE-Bench/resolve/main"
PUB_CACHE_DIR, PRIV_CACHE_DIR, BIN_CACHE_DIR = CACHE_DIR / "pub_eval_cache", CACHE_DIR / "priv_eval_cache", CACHE_DIR / "bin_cache"

ALLOW_NON_AC_PRIV = {"ahc001", "ahc003", "ahc008", "ahc011", "ahc013", "ahc014", "ahc016", "ahc017", "ahc018", "ahc019", "ahc022", "ahc023", "ahc025", "ahc027", "ahc029", "ahc030", "ahc031", "ahc033", "ahc036", "ahc038", "ahc040", "ahc043", "ahc045", "ahc048", "ahc051", "awtf2025heuristic", "future-contest-2022-qual"}
ALLOW_NON_AC_PUB = {"ahc016", "ahc017", "ahc018", "ahc019", "ahc022", "ahc025", "ahc027", "ahc029", "ahc030", "ahc031", "ahc033", "ahc036", "ahc038", "ahc040", "ahc043", "ahc045"}
ALE_LITE_10 = {"ahc008", "ahc011", "ahc015", "ahc016", "ahc024", "ahc025", "ahc026", "ahc027", "ahc039", "ahc046"}

_AVAILABLE = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
_CORES = sorted({int(x) for x in os.environ.get("ALE_CORES", "").split(",") if x.strip().isdigit()}) or _AVAILABLE
_CORE_Q: "queue.Queue[int]" = queue.Queue()
for _c in _CORES:
    _CORE_Q.put(_c)
_CASE_POOL = ThreadPoolExecutor(max_workers=len(_CORES))
_CPP = ["g++", "-O2", "-std=gnu++20", "-march=native", "-pipe"]
_PCH_LOCK = threading.Lock()
_PCH: tempfile.TemporaryDirectory | None = None
_TASKSET, _PRLIMIT = shutil.which("taskset"), shutil.which("prlimit")


def prepare_cpp_header() -> bool:
    """Build once per launch, off the request path. No candidate text goes into the header."""
    global _PCH
    with _PCH_LOCK:
        if _PCH is not None:
            return True
        tmp = None
        try:
            tmp = tempfile.TemporaryDirectory(prefix="swarm_pch_")
            root = Path(tmp.name)
            source = root / "common.hpp"
            source.write_text("#include <bits/stdc++.h>\n")
            (root / "include/bits").mkdir(parents=True)
            output = root / "include/bits/stdc++.h.gch"
            subprocess.run([*_CPP, "-x", "c++-header", "-o", str(output), str(source)],
                           timeout=45, check=True, capture_output=True, env=candidate_env())
        except (OSError, subprocess.SubprocessError):
            # PCH support is optional. A failed build must not reject valid submissions.
            if tmp is not None:
                tmp.cleanup()
            return False
        _PCH = tmp
        return True


def _case_command(cmd: list[str], core: int, memory: int) -> list[str]:
    """Set limits after exec: never run Python preexec_fn in the threaded judge."""
    stack = min(memory // 4, 256 * 1024 * 1024)
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    if hard != resource.RLIM_INFINITY:
        stack = min(stack, hard)
    if _TASKSET and _PRLIMIT:
        return [_TASKSET, "-c", str(core), _PRLIMIT, f"--stack={stack}:", f"--as={memory}:{memory}", "--", *cmd]
    setup = (
        "import os,resource,sys;"
        f"resource.setrlimit(resource.RLIMIT_STACK,({stack},{hard}));"
        f"resource.setrlimit(resource.RLIMIT_AS,({memory},{memory}));"
        f"os.sched_setaffinity(0,{{{core}}}) if hasattr(os,'sched_setaffinity') else None;"
        "os.execv(sys.argv[1],sys.argv[1:])"
    )
    return [sys.executable, "-I", "-S", "-c", setup, *cmd]

_ALE_SYSTEM = """You are an autonomous AtCoder Heuristic Contest (AHC) algorithm engineer solving an NP-hard optimization problem in C++20.
Hard requirements:
1. Submit ONE complete, self-contained ```cpp``` block (compiled with `g++ -O2 -std=gnu++20 -march=native`, standard STL headers only).
2. For REACTIVE problems, flush stdout (`std::cout << std::flush;`) after EVERY query/turn.
3. Respect ALL constraints and finish strictly before the time limit using `std::chrono::steady_clock` (<= 80% of TL so you never TLE on unseen private seeds)."""


@dataclass
class RankPerfMap:
    data: dict[float, int]
    keys: list[float]

    @classmethod
    def from_csv(cls, path: Path) -> "RankPerfMap":
        raw = [(int(r["rank"]), int(r["performance"])) for r in csv.DictReader(open(path, encoding="utf-8"))]
        data = {float((raw[i][0] + raw[i + 1][0] - 1) / 2): raw[i][1] for i in range(len(raw) - 1) if raw[i][0] != raw[i + 1][0]}
        data[float(raw[-1][0])] = raw[-1][1]
        return cls(data, sorted(data))

    def get_performance(self, rank: float) -> int:
        r = float(rank)
        if r in self.data:
            return self.data[r]
        if r <= self.keys[0]:
            return self.data[self.keys[0]]
        if r >= self.keys[-1]:
            return self.data[self.keys[-1]]
        lo, hi = 0, len(self.keys) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if r < self.keys[mid] else (mid, hi)
        r0, r1 = self.keys[lo], self.keys[hi]
        return round(self.data[r0] + (self.data[r1] - self.data[r0]) * (r - r0) / (r1 - r0))


@dataclass
class RelativeResultsTable:
    relative_score_type: str
    relative_max_score: int
    absolute_scores: list[list[int]]
    _abs_arr: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _orig_best: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _orig_rl: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _orig_totals: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _orig_ok: bool = field(default=False, init=False, repr=False, compare=False)

    @classmethod
    def from_csv(cls, path: Path, rtype: str, rmax: int) -> "RelativeResultsTable":
        with open(path, encoding="utf-8") as f:
            rd = csv.reader(f)
            cols: list[list[int]] = [[] for _ in next(rd)]
            for row in rd:
                for j, v in enumerate(row):
                    cols[j].append(int(v))
        return cls(rtype, rmax, cols)

    def _ensure_precomputed(self) -> np.ndarray:
        if self._abs_arr is None:
            arr = np.asarray(self.absolute_scores, dtype=np.int64)
            self._abs_arr = arr
            rtype, rmax = self.relative_score_type, int(self.relative_max_score)
            if arr.size and rtype in ("max", "min"):
                if rtype == "max":
                    best = np.maximum(arr.max(axis=1), 0)
                    max_val = int(best.max())
                else:
                    positive = arr > 0
                    braw = np.where(positive, arr, np.iinfo(np.int64).max).min(axis=1)
                    best = np.where(positive.any(axis=1), braw, 0)
                    max_val = int(best.max())
                if max_val * rmax < (1 << 62):
                    pos = (arr > 0) & (best[:, None] > 0)
                    if rtype == "max":
                        denom = np.where(best > 0, best, 1)[:, None]
                        num = np.where(pos, arr, 0) * rmax
                    else:
                        denom = np.where(pos, arr, 1)
                        num = np.where(pos, best[:, None], 0) * rmax
                    q, rem = np.divmod(num, denom)
                    rl = np.where(pos, q + ((rem << 1) >= denom), 0)
                    self._orig_best = best
                    self._orig_rl = rl
                    self._orig_totals = rl.sum(axis=0)
                    self._orig_ok = True
        return self._abs_arr

    def recalculate_relative_score(self, new_scores: list[int]) -> tuple[int, list[int], list[int]]:
        rtype, rmax = self.relative_score_type, int(self.relative_max_score)
        try:
            arr = self._ensure_precomputed()
            ns = np.asarray(new_scores, dtype=np.int64)
        except OverflowError:
            return self._scalar_scores(new_scores)
        if arr.size == 0:
            return 0, [], [0]
        if ns.size != len(arr) or rmax * len(arr) >= (1 << 62):
            return self._scalar_scores(new_scores)
        if rtype in ("max", "min") and self._orig_ok:
            orig_best = self._orig_best
            assert orig_best is not None and self._orig_rl is not None and self._orig_totals is not None
            if rtype == "max":
                new_best = np.maximum(orig_best, np.maximum(ns, 0))
            else:
                ns_pos = ns > 0
                new_best = np.where(ns_pos & ((orig_best == 0) | (ns < orig_best)), ns, orig_best)
            max_prod_val = max(int(new_best.max()), int(ns.max()))
            if max_prod_val * rmax < (1 << 62):
                pos_c = (ns > 0) & (new_best > 0)
                if rtype == "max":
                    denom_c = np.where(new_best > 0, new_best, 1)
                    num_c = np.where(pos_c, ns, 0) * rmax
                else:
                    denom_c = np.where(pos_c, ns, 1)
                    num_c = np.where(pos_c, new_best, 0) * rmax
                qc, rc = np.divmod(num_c, denom_c)
                new_rel_arr = np.where(pos_c, qc + ((rc << 1) >= denom_c), 0)
                changed = np.flatnonzero(new_best != orig_best)
                if changed.size == 0:
                    totals = self._orig_totals
                else:
                    sub = arr[changed]
                    nb = new_best[changed]
                    pos_s = (sub > 0) & (nb[:, None] > 0)
                    if rtype == "max":
                        denom_s = np.where(nb > 0, nb, 1)[:, None]
                        num_s = np.where(pos_s, sub, 0) * rmax
                    else:
                        denom_s = np.where(pos_s, sub, 1)
                        num_s = np.where(pos_s, nb[:, None], 0) * rmax
                    qs, rs = np.divmod(num_s, denom_s)
                    rl_sub = np.where(pos_s, qs + ((rs << 1) >= denom_s), 0)
                    totals = self._orig_totals + (rl_sub - self._orig_rl[changed]).sum(axis=0)
                ov = int(new_rel_arr.sum())
                all_s = np.sort(np.append(totals, ov))[::-1].tolist()
                return ov, new_rel_arr.tolist(), all_s
        elif rtype in ("rank_max", "rank_min"):
            cs = np.concatenate((arr, ns[:, None]), axis=1)
            n_cases, n_sub = cs.shape
            rl = np.zeros_like(cs)
            for idx in range(n_cases):
                row = cs[idx]
                valid_mask = row >= 0
                if not np.any(valid_mask):
                    continue
                v = row[valid_mask]
                s_asc = np.sort(v)
                left = np.searchsorted(s_asc, v, side="left")
                right = np.searchsorted(s_asc, v, side="right")
                nl = (len(s_asc) - right) if rtype == "rank_max" else left
                cnt = right - left
                # Preserve the original order of operations at half-integer ties.
                rl[idx, valid_mask] = np.rint(rmax * (1.0 - (nl + (cnt - 1) * 0.5) / n_sub)).astype(np.int64)
            new_rel = rl[:, -1].tolist()
            totals = rl[:, :-1].sum(axis=0)
            ov = int(rl[:, -1].sum())
            all_s = np.sort(np.append(totals, ov))[::-1].tolist()
            return ov, new_rel, all_s

        return self._scalar_scores(new_scores)

    def _scalar_scores(self, new_scores: list[int]) -> tuple[int, list[int], list[int]]:
        """Arbitrary-precision reference for large products, totals or inputs."""
        rtype, rmax = self.relative_score_type, int(self.relative_max_score)
        n_u = len(self.absolute_scores[0])
        totals_py, new_rel_py = [0] * n_u, []
        for ns_v, ex in zip(new_scores, self.absolute_scores):
            cs_row = [*ex, -1 if ns_v < 0 else ns_v]
            if rtype in ("max", "min"):
                val = [s for s in cs_row if (s >= 0 if rtype == "max" else s > 0)]
                best_v = (max(val) if rtype == "max" else min(val)) if val else 0
                rl_row = [0 if (u <= 0 or best_v <= 0) else ((rmax * u // best_v + (1 if (rmax * u % best_v) * 2 >= best_v else 0)) if rtype == "max" else (rmax * best_v // u + (1 if (rmax * best_v % u) * 2 >= u else 0))) for u in cs_row]
            else:
                cnt_c, n_sub_py, nl_py, rmap = Counter(s for s in cs_row if s >= 0), len(cs_row), 0, {}
                for s in sorted(cnt_c, reverse=(rtype == "rank_max")):
                    rmap[s] = round(rmax * (1.0 - (nl_py + (cnt_c[s] - 1) / 2.0) / n_sub_py)); nl_py += cnt_c[s]
                rl_row = [rmap[u] if u >= 0 else 0 for u in cs_row]
            new_rel_py.append(rl_row[-1])
            for u in range(n_u):
                totals_py[u] += rl_row[u]
        ov_py = sum(new_rel_py)
        return ov_py, new_rel_py, sorted([*totals_py, ov_py], reverse=True)


@dataclass
class ALEStandings:
    srl: list[tuple[int, int, int]]
    top1_score: int
    n_humans: int
    rel: RelativeResultsTable | None

    @classmethod
    def from_files(cls, st_csv: Path, rel_csv: Path | None, rtype: str | None, rmax: int | None) -> "ALEStandings":
        rows = [(int(r["rank"]), int(r["score"])) for r in csv.DictReader(open(st_csv, encoding="utf-8"))]
        srl, r0 = [], rows[0][0]
        for i in range(1, len(rows)):
            if rows[i - 1][1] != rows[i][1]:
                srl.append((rows[i - 1][1], r0, rows[i][0] - 1)); r0 = rows[i][0]
        srl.append((rows[-1][1], rows[-1][0], rows[-1][0]))
        nz = [s for _, s in rows if s > 0]
        rel = RelativeResultsTable.from_csv(rel_csv, rtype or "max", int(rmax or 10**9)) if (rel_csv and rel_csv.exists()) else None
        return cls(srl, nz[0] if nz else 1, rows[-1][0], rel)

    def get_rank_and_score(self, scores: list[int], acs: list[bool], allow_non_ac: bool) -> tuple[int, float, int]:
        last_r = self.srl[-1][1]
        if (not allow_non_ac) and (not all(acs)):
            return last_r, float(last_r), 0
        if self.rel is not None:
            ov, _, all_r = self.rel.recalculate_relative_score([s if ok else -1 for s, ok in zip(scores, acs)])
            if ov == 0:
                return last_r, float(last_r), 0
            rk, ta = 1, 0.0
            for s in all_r:
                if ov > s:
                    break
                if ov == s:
                    ta += 0.5
                else:
                    rk += 1
            return rk, float(rk) + max(ta - 1.0, 0.0), ov
        ov = sum(s for s, ok in zip(scores, acs) if ok)
        if ov <= 0:
            return last_r, float(last_r), 0
        for sc, lo, hi in self.srl:
            if ov > sc:
                return lo, float(lo), ov
            if ov == sc:
                return lo, float((lo + hi) / 2.0), ov
        return last_r, float(last_r), ov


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
    pub_case_files: list[Path]
    priv_case_files: list[Path]
    standings: ALEStandings
    rank_perf: RankPerfMap
    allow_non_ac_public: bool
    allow_non_ac_private: bool


def _gen_cases(gen_bin: Path, seeds: list[int], out_dir: Path) -> list[Path]:
    exp = [out_dir / f"{i:04d}.txt" for i in range(len(seeds))]
    if all(p.exists() and p.stat().st_size > 0 for p in exp):
        return exp
    out_dir.mkdir(parents=True, exist_ok=True)
    sf = out_dir / "seeds.txt"; sf.write_text("\n".join(map(str, seeds)) + "\n", encoding="utf-8")
    wd = out_dir / "_gen_tmp"; wd.mkdir(exist_ok=True)
    r = subprocess.run([str(gen_bin.resolve()), str(sf.resolve())], cwd=wd, capture_output=True, text=True, timeout=180, env=candidate_env())
    if r.returncode != 0:
        raise RuntimeError(f"gen failed: {r.stderr[-300:]}")
    generated = sorted((wd / "in").glob("*.txt"))
    if len(generated) != len(seeds):
        raise RuntimeError(f"Expected {len(seeds)} cases; generated {len(generated)}")
    for i, gf in enumerate(generated):
        gf.rename(out_dir / f"{i:04d}.txt")
    shutil.rmtree(wd, ignore_errors=True)
    return exp


def load_ale_problem(pid: str) -> ALEProblem:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pdir = CACHE_DIR / pid
    with open(CACHE_DIR / f".{pid}.lock", "w", encoding="utf-8") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
        if not (pdir / "data.json").exists():
            zp = CACHE_DIR / f"{pid}.zip"
            urllib.request.urlretrieve(f"{HF_BASE_URL}/{pid}.zip", zp)
            with zipfile.ZipFile(zp) as z:
                z.extractall(CACHE_DIR)
            zp.unlink(missing_ok=True)
        td = pdir / "tools"
        gen, tester = (td / "target/release/gen").resolve(), (td / "target/release/tester").resolve()
        if not gen.exists() or not tester.exists():
            subprocess.run(["cargo", "build", "--release"], cwd=td, check=True, capture_output=True, text=True, timeout=240)
        d = json.loads((pdir / "data.json").read_text(encoding="utf-8"))
        pub_files = _gen_cases(gen, d["seeds"]["public_lite"], pdir / "cases_pub_lite")
        priv_files = _gen_cases(gen, d["seeds"]["private_lite"], pdir / "cases_priv_lite")
    m, c = d["metadata"], d["constraints"]
    return ALEProblem(
        pid, pid in ALE_LITE_10, str(m.get("title", pid)), m["problem_type"], m["score_type"],
        float(c["time_limit"]), int(c["memory_limit"]), (pdir / "statement_en.md").read_text(encoding="utf-8"),
        (pdir / "example_input.txt").read_text(encoding="utf-8")[:1500] if (pdir / "example_input.txt").exists() else "",
        (pdir / "example_output.txt").read_text(encoding="utf-8")[:1000] if (pdir / "example_output.txt").exists() else "",
        tester, pub_files, priv_files,
        ALEStandings.from_files(pdir / "standings_scores_lite.csv", pdir / "relative_results_lite.csv", m.get("relative_score_type"), m.get("relative_max_score")),
        RankPerfMap.from_csv(pdir / "performance.csv"), pid in ALLOW_NON_AC_PUB, pid in ALLOW_NON_AC_PRIV,
    )


@dataclass
class CaseEval:
    seed_idx: int
    ac: bool
    verdict: str
    score: int
    elapsed_s: float
    message: str = ""


@dataclass
class ALEEvalResult:
    compiled: bool
    all_ac: bool
    ac_count: int
    n_cases: int
    overall_score: int
    mean_ac_score: float
    mean_elapsed_s: float
    max_elapsed_s: float
    compile_error: str = ""
    cases: list[CaseEval] = field(default_factory=list)
    private_rank: int | None = None
    private_performance: int | None = None
    private_human_pct: float = 0.0
    private_norm_top1: float = 0.0
    private_p10_ratio: float = 0.0


def extract_cpp_code(text: str) -> str:
    if not text:
        return ""
    bs = re.findall(r"```(?:cpp|c\+\+|cxx|cc)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if bs:
        return next((b.strip() for b in reversed(bs) if "main" in b), max(bs, key=len).strip())
    return text[text.find("#include"):].strip() if "#include" in text else text.strip()


def _parse_score(stderr: str, stdout: str = "") -> tuple[int | None, str]:
    comb = (stderr or "") + "\n" + (stdout or "")
    ms = re.findall(r"Score\s*=\s*(-?\d+)", comb)
    lines = [l.strip() for l in (stderr or comb).splitlines() if l.strip() and not l.strip().startswith("Score")]
    return (int(ms[-1]), lines[-1][:180] if lines else "") if ms else (None, lines[-1][:180] if lines else "No score")


def _run_case_pinned(prob: ALEProblem, sol_bin: Path, idx: int, in_f: Path) -> CaseEval:
    cid = _CORE_Q.get()
    try:
        tl, mem = prob.time_limit, max(prob.memory_limit, 1024 * 1024 * 1024)
        def _exec(cmd: list[str], fin, fout, to: float) -> tuple[bool, int, bytes, float]:
            t0 = time.perf_counter()
            p = subprocess.Popen(_case_command(cmd, cid, mem), stdin=fin, stdout=fout, stderr=subprocess.PIPE,
                                 start_new_session=True, env=candidate_env())
            try:
                _, eb = p.communicate(timeout=to)
                return False, int(p.returncode or 0), eb or b"", time.perf_counter() - t0
            except subprocess.TimeoutExpired:
                try: os.killpg(p.pid, signal.SIGKILL)
                except OSError: pass
                try: p.communicate(timeout=2.0)
                except Exception: pass
                return True, -9, b"", to
            finally:
                try: os.killpg(p.pid, signal.SIGKILL)
                except OSError: pass

        if prob.problem_type == "batch":
            with tempfile.NamedTemporaryFile(mode="wb", suffix=".out", dir=fast_temp_dir("swarm_ale"), delete=False) as tmp:
                op = Path(tmp.name)
            try:
                with open(in_f, "rb") as fin, open(op, "wb") as fout:
                    to, rc, eb, dt = _exec([str(sol_bin)], fin, fout, tl + 0.20)
                if to or dt > tl + 0.08:
                    return CaseEval(idx, False, "TLE", 0, dt, f"Exceeded TL {tl:.1f}s")
                if rc != 0:
                    return CaseEval(idx, False, "RE", 0, dt, f"Exit {rc}: {eb.decode('utf-8', 'replace')[-160:].strip()}")
                j = subprocess.run([str(prob.tester_bin), str(in_f), str(op)], capture_output=True, text=True, timeout=15.0, env=candidate_env())
                sc, msg = _parse_score(j.stderr, j.stdout)
                return CaseEval(idx, True, "AC", sc, dt, "") if (j.returncode == 0 and sc and sc > 0) else CaseEval(idx, False, "WA", 0, dt, msg)
            finally:
                op.unlink(missing_ok=True)
        with open(in_f, "rb") as fin:
            to, rc, eb, dt = _exec([str(prob.tester_bin), str(sol_bin)], fin, subprocess.DEVNULL, tl + 1.8)
        if to:
            return CaseEval(idx, False, "TLE", 0, dt, f"Reactive exceeded TL {tl:.1f}s")
        sc, msg = _parse_score(eb.decode("utf-8", "replace"))
        if sc and sc > 0:
            return CaseEval(idx, True, "AC", sc, dt, "")
        return CaseEval(idx, False, "TLE" if dt > tl + 0.6 else ("RE" if rc != 0 else "WA"), 0, dt, msg or f"rc={rc}")
    finally:
        _CORE_Q.put(cid)


class ALEEvaluator:
    def __init__(self, prob: ALEProblem, n_cores: int | None = None) -> None:
        if not set(_CORES).issubset(_AVAILABLE):
            raise ValueError(f"ALE_CORES must be a subset of {_AVAILABLE}")
        for directory in (PUB_CACHE_DIR, PRIV_CACHE_DIR, BIN_CACHE_DIR):
            directory.mkdir(parents=True, exist_ok=True)
        self.prob = prob
        self.n_cores = max(1, min(len(_CORES) if n_cores is None else n_cores, len(_CORES)))

    def _compile_cached(self, code: str) -> tuple[Path | None, str]:
        h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:24]
        cb = BIN_CACHE_DIR / f"sol_{h}"
        eb = BIN_CACHE_DIR / f"sol_{h}.err"
        if cb.exists() and cb.stat().st_size > 1024:
            return cb, ""
        if eb.is_file():
            return None, eb.read_text(encoding="utf-8")
        with (BIN_CACHE_DIR / f"compile_{h[:2]}.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if cb.is_file() and cb.stat().st_size > 1024:
                return cb, ""
            if eb.is_file():
                return None, eb.read_text(encoding="utf-8")
            return self._compile(code, h, cb, eb)

    def _compile(self, code: str, h: str, cb: Path, eb: Path) -> tuple[Path | None, str]:
        # No forced include. Keep sources with macro/pragma preambles on the ordinary path.
        include = []
        if _PCH is not None and code.lstrip().startswith("#include <bits/stdc++.h>"):
            include = ["-I", str(Path(_PCH.name) / "include")]
        with tempfile.TemporaryDirectory(prefix=f"ale_{h[:8]}_", dir=fast_temp_dir("swarm_ale_cc")) as td:
            src = Path(td) / "sol.cpp"; src.write_text(code, encoding="utf-8")
            tmp = BIN_CACHE_DIR / f"sol_{h}.{Path(td).name}.tmp"
            try:
                r = subprocess.run([*_CPP, *include, "-o", str(tmp), str(src)], capture_output=True, text=True, timeout=30.0, env=candidate_env())
            except subprocess.TimeoutExpired:
                tmp.unlink(missing_ok=True); return None, "Compile timeout (>30s)"
            if r.returncode != 0:
                tmp.unlink(missing_ok=True)
                msg = (r.stderr or r.stdout)[-400:].strip()
                if r.returncode < 0 or "Killed" in msg or "No space left" in msg:
                    return None, msg
                try:
                    tmp_e = BIN_CACHE_DIR / f"sol_{h}.{Path(td).name}.err"
                    tmp_e.write_text(msg, encoding="utf-8")
                    os.replace(tmp_e, eb)
                except OSError:
                    pass
                return None, msg
            os.replace(tmp, cb)
            return cb, ""

    def _cases(self, binary: Path, files: list[Path], strict: bool) -> list[CaseEval]:
        """Refill a bounded window on each completion, reporting in seed order."""
        limit = len(files)
        active = {}
        results = {}
        next_id = 0
        try:
            while active or next_id < limit:
                while len(active) < self.n_cores and next_id < limit:
                    job = _CASE_POOL.submit(_run_case_pinned, self.prob, binary, next_id, files[next_id])
                    active[job] = next_id
                    next_id += 1
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for job in done:
                    idx = active.pop(job)
                    result = results[idx] = job.result()
                    if strict and not result.ac:
                        # Keep the same reported prefix as the old batch barrier,
                        # even when a later case finishes first.
                        limit = min(limit, (idx // self.n_cores + 1) * self.n_cores)
                for job, idx in list(active.items()):
                    if idx >= limit and job.cancel():
                        del active[job]
        finally:
            for job in active:
                job.cancel()
        return [results[i] for i in range(limit)]

    def _eval_split(self, code: str, private: bool) -> ALEEvalResult:
        tag = f"{self.prob.problem_id}\n{code}" if private else f"v2:{self.prob.problem_id}::{code}"
        cf = (PRIV_CACHE_DIR if private else PUB_CACHE_DIR) / f"{self.prob.problem_id}_{hashlib.sha256(tag.encode('utf-8')).hexdigest()[:24]}.json"
        if cf.exists():
            try:
                cached = json.loads(cf.read_text(encoding="utf-8"))
                cached["cases"] = [CaseEval(**case) for case in cached.get("cases", [])]
                return ALEEvalResult(**cached)
            except Exception:
                pass
        files = self.prob.priv_case_files if private else self.prob.pub_case_files
        sb, cerr = self._compile_cached(code)
        if sb is None:
            lr = self.prob.standings.n_humans
            return ALEEvalResult(False, False, 0, len(files), 0, 0.0, 0.0, 0.0, cerr, private_rank=lr if private else None, private_performance=self.prob.rank_perf.get_performance(lr) if private else None)
        strict_priv = private and not self.prob.allow_non_ac_private
        cases = self._cases(sb, files, strict_priv)
        acs = [c for c in cases if c.ac]
        sc_list = [c.score for c in acs]
        if private:
            all_ac = len(acs) == len(files)
            if strict_priv and not all_ac:
                rk = self.prob.standings.srl[-1][1]
                prk, ov = float(rk), 0
            else:
                rk, prk, ov = self.prob.standings.get_rank_and_score([c.score for c in cases], [c.ac for c in cases], self.prob.allow_non_ac_private)
            perf = self.prob.rank_perf.get_performance(prk)
            hpct = max(0.0, min(100.0, 100.0 * (1.0 - (rk - 1) / max(self.prob.standings.n_humans - 1, 1))))
            nt1 = float(ov / max(self.prob.standings.top1_score, 1)) if ov > 0 else 0.0
            p10 = 0.0
            if len(sc_list) >= 10:
                arr = np.asarray(sc_list, float); med = float(np.median(arr))
                p10 = float(med / max(float(np.quantile(arr, 0.90)), 1e-9)) if self.prob.score_type == "minimize" else float(float(np.quantile(arr, 0.10)) / max(med, 1e-9))
            res = ALEEvalResult(True, all_ac, len(acs), len(files), ov, float(np.mean(sc_list)) if sc_list else 0.0, float(np.mean([c.elapsed_s for c in cases])), float(np.max([c.elapsed_s for c in cases])), private_rank=rk, private_performance=perf, private_human_pct=hpct, private_norm_top1=nt1, private_p10_ratio=p10)
        else:
            all_ac = len(acs) == len(cases)
            ov = 0 if (not self.prob.allow_non_ac_public and not all_ac) else sum(sc_list)
            res = ALEEvalResult(True, all_ac, len(acs), len(cases), ov, float(np.mean(sc_list)) if sc_list else 0.0, float(np.mean([c.elapsed_s for c in cases])), float(np.max([c.elapsed_s for c in cases])), cases=cases)
        try:
            with tempfile.NamedTemporaryFile("w", dir=cf.parent, delete=False) as handle:
                tmp = Path(handle.name)
                json.dump(asdict(res), handle)
            os.replace(tmp, cf)
        except OSError:
            pass
        return res

    def evaluate_public(self, code: str) -> ALEEvalResult:
        return self._eval_split(code, False)

    def evaluate_private(self, code: str) -> ALEEvalResult:
        return self._eval_split(code, True)


class ALEBenchAdapter:
    system_prompt = _ALE_SYSTEM
    code_lang = "cpp"
    score_key = "pub_mean_ac_score"
    valid_key = "pub_has_ac"
    code_feat_fn = staticmethod(extract_cpp_features)

    def __init__(self, prob: ALEProblem, eval_sem: asyncio.Semaphore | None = None) -> None:
        self.prob = prob
        self.ev = ALEEvaluator(prob, n_cores=len(_CORES))
        self._flights = EvaluationFlights(eval_sem)
        self.higher_is_better = prob.score_type != "minimize"

    def task_header(self) -> str:
        p = self.prob
        parts = [f"=== ALE-Bench Problem: {p.problem_id} — {p.title} ===",
                 f"Type: {p.problem_type.upper()} | Objective: {p.score_type.upper()} | TL: {p.time_limit:.1f}s | ML: {p.memory_limit // (1024*1024)} MiB",
                 "", p.statement_en[:6500] + ("\n...[truncated]..." if len(p.statement_en) > 6500 else "")]
        if p.example_input:
            parts.append(f"\n--- Example Input ---\n{p.example_input[:550]}")
        if p.example_output:
            parts.append(f"\n--- Example Output ---\n{p.example_output[:350]}")
        return "\n".join(parts)

    def rank_key(self, step: dict[str, Any]) -> tuple[int, int, float]:
        if not step.get("pub_has_ac"):
            return (0, 0, -1e18)
        sc = float(step.get("pub_mean_ac_score", 0.0))
        obj = (-sc if sc > 0 else -1e18) if self.prob.score_type == "minimize" else sc
        return (1 if step.get("pub_all_ac") else 0, int(step.get("pub_ac_count", 0)), obj)

    def turn_suffix(self) -> str:
        return f" (<= {0.80 * self.prob.time_limit:.2f}s)"

    async def _run(self, code: str, private: bool = False) -> ALEEvalResult:
        fn = self.ev.evaluate_private if private else self.ev.evaluate_public
        return await self._flights.run(private, code, fn, code)

    def _build_step(self, round_idx: int, a: int, mid: str, r: LLMResponse, code: str, res: ALEEvalResult) -> dict[str, Any]:
        meta = parse_swarm_metadata(r.content, has_code=bool(code))
        err = r.error or res.compile_error or next((f"{c.verdict}: {c.message}" for c in res.cases if not c.ac), "")
        return {
            "round_idx": round_idx, "agent_idx": a, "model_short_id": mid, "action": meta.action,
            "parent_agents": meta.parent_agents, "raw_parents": meta.raw_parents, "board_note": meta.board_note,
            "code": code, "compiled": res.compiled, "pub_all_ac": res.all_ac, "pub_ac_count": res.ac_count,
            "pub_n_cases": res.n_cases, "pub_overall_score": res.overall_score, "pub_mean_ac_score": res.mean_ac_score,
            "pub_mean_elapsed_s": res.mean_elapsed_s, "pub_max_elapsed_s": res.max_elapsed_s,
            "pub_has_ac": bool(res.compiled and res.ac_count > 0), "error": err[:260],
            "summary_line": f"AC={res.ac_count}/{res.n_cases}, max_t={res.max_elapsed_s*1000:.0f}ms ({self.prob.score_type})",
            "estimated_usd": r.estimated_usd, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
            "reasoning_tokens": r.reasoning_tokens, "cached_tokens": r.cached_tokens,
            "latency_s": r.latency_s, "finish_reason": r.finish_reason, "provider": r.provider,
        }

    async def eval_one(self, round_idx: int, agent_idx: int, mid: str, r: LLMResponse, inflight: dict[Any, asyncio.Task]) -> dict[str, Any]:
        code = extract_cpp_code(r.content) if ("```" in (r.content or "") or "#include" in (r.content or "")) else ""
        if not code.strip():
            res = ALEEvalResult(False, False, 0, len(self.prob.pub_case_files), 0, 0.0, 0.0, 0.0, "No code (coordinate_only)")
        else:
            task = inflight.get(code)
            if task is None:
                task = asyncio.create_task(self._run(code))
                inflight[code] = task
            res = await task
        return self._build_step(round_idx, agent_idx, mid, r, code, res)

    async def eval_round(self, round_idx: int, round_models: list[str], resps: list[LLMResponse]) -> list[dict[str, Any]]:
        codes = [extract_cpp_code(r.content) if ("```" in (r.content or "") or "#include" in (r.content or "")) else "" for r in resps]
        empty_res = ALEEvalResult(False, False, 0, len(self.prob.pub_case_files), 0, 0.0, 0.0, 0.0, "No code (coordinate_only)")
        evals = await eval_unique_async(codes, lambda c: self._run(c) if c.strip() else asyncio.sleep(0, result=empty_res))
        return [self._build_step(round_idx, a, mid, r, code, res)
                for a, (mid, r, code, res) in enumerate(zip(round_models, resps, codes, evals))]

    async def finalize(self, cond: ConditionSpec, steps: list[dict[str, Any]], best: dict[str, Any] | None, emergent: dict[str, Any], wall_s: float) -> dict[str, Any]:
        p = self.prob
        lr = p.standings.n_humans
        last_perf = int(p.rank_perf.get_performance(lr))
        agent_bests = best_steps_by_agent(steps, len(cond.roster), self.valid_key, self.rank_key)
        unique_codes = list(dict.fromkeys(
            c for s in (best, *agent_bests) if s and (c := s.get("code"))
        ))
        evals = await asyncio.gather(*(self._run(c, private=True) for c in unique_codes))
        seen: dict[str, ALEEvalResult] = dict(zip(unique_codes, evals))
        if best and best.get("code") in seen:
            priv = seen[best["code"]]
        else:
            priv = ALEEvalResult(False, False, 0, len(p.priv_case_files), 0, 0.0, 0.0, 0.0, private_rank=lr, private_performance=last_perf)
        per_agent = []
        for a, ba in enumerate(agent_bests):
            if ba is None:
                per_agent.append({
                    "agent_idx": a, "model": cond.roster[a], "dev_valid": False,
                    "dev_rank": [0, 0, -1e18], "round_idx": -1, "ood_valid": False, "ood_score": last_perf,
                })
                continue
            ap = seen[ba["code"]]
            per_agent.append({
                "agent_idx": a, "model": ba.get("model_short_id") or cond.roster[a], "dev_valid": True,
                "dev_rank": list(self.rank_key(ba)), "round_idx": int(ba["round_idx"]),
                "ood_valid": bool(ap.compiled), "ood_score": int(ap.private_performance or 0),
            })
        return {
            "benchmark": "ale_bench", "problem_id": p.problem_id, "is_lite": p.is_lite, "problem_type": p.problem_type, "score_type": p.score_type,
            "condition_id": cond.condition_id, "k_families": cond.k_families, "swarm_size": cond.swarm_size, "mode": cond.mode,
            "roster": list(cond.round_roster or cond.roster), "rounds": cond.rounds, "total_calls": len(steps),
            "total_usd": sum(s["estimated_usd"] for s in steps), "wall_time_s": wall_s,
            "best_pub_ac": best["pub_ac_count"] if best else 0, "best_pub_n": len(p.pub_case_files),
            "best_pub_score": best["pub_overall_score"] if best else 0, "best_pub_mean_ac": best["pub_mean_ac_score"] if best else 0.0,
            "best_agent_idx": best["agent_idx"] if best else -1, "best_round_idx": best["round_idx"] if best else -1,
            "best_model": best["model_short_id"] if best else "", "best_code": best["code"] if best else "",
            "priv_compiled": priv.compiled, "priv_all_ac": priv.all_ac, "priv_ac_count": priv.ac_count, "priv_n_cases": priv.n_cases,
            "priv_overall_score": priv.overall_score, "priv_rank": int(priv.private_rank or p.standings.n_humans),
            "priv_performance": int(priv.private_performance or 0), "priv_human_pct": float(priv.private_human_pct),
            "priv_norm_top1": float(priv.private_norm_top1), "priv_p10_ratio": float(priv.private_p10_ratio),
            "priv_mean_elapsed_s": float(priv.mean_elapsed_s), "per_agent_ood": per_agent,
            "emergent": emergent, "steps": steps,
        }
