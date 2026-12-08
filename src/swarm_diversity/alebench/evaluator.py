"""Native C++20 compiler, official Rust judge runner, and asymmetric H3 heuristic probes for ALE-Bench."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import resource
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from swarm_diversity.alebench.data import ALEProblem, CACHE_DIR

PRIV_CACHE_DIR = CACHE_DIR / "priv_eval_cache"
PRIV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
PUB_CACHE_DIR = CACHE_DIR / "pub_eval_cache"
PUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Global dedicated-core pool so concurrent evaluations saturate allowed cores with zero core-sharing contention
_ALE_CORES_ENV = os.environ.get("ALE_CORES", "").strip()
if _ALE_CORES_ENV:
    _CORE_IDS = [int(x) for x in _ALE_CORES_ENV.split(",") if x.strip().isdigit()]
else:
    _CORE_IDS = list(range(max(1, os.cpu_count() or 4)))
_N_TOTAL_CORES = max(1, len(_CORE_IDS))
_CORE_QUEUE: "queue.Queue[int]" = queue.Queue()
for _cid in _CORE_IDS:
    _CORE_QUEUE.put(_cid)


def _run_one_case_pinned(
    prob: ALEProblem,
    sol_bin: Path,
    case_idx: int,
    in_file: Path,
) -> CaseEval:
    core_id = _CORE_QUEUE.get()
    try:
        return _run_one_case(prob, sol_bin, case_idx, in_file, core_id)
    finally:
        _CORE_QUEUE.put(core_id)


@dataclass
class CaseEval:
    seed_idx: int
    ac: bool
    verdict: str  # "AC" | "WA" | "TLE" | "RE" | "CE"
    score: int
    elapsed_s: float
    message: str = ""


@dataclass
class ALEEvalResult:
    compiled: bool
    all_ac: bool
    ac_count: int
    n_cases: int
    overall_score: int  # sum of AC scores (or 0 if strict short-contest fail)
    mean_ac_score: float
    mean_elapsed_s: float
    max_elapsed_s: float
    compile_error: str = ""
    cases: list[CaseEval] = field(default_factory=list)
    # Sealed private fields
    private_rank: int | None = None
    private_performance: int | None = None  # Official AtCoder Human Elo Performance
    private_human_pct: float = 0.0  # 100 * (1 - (rank - 1) / n_humans)
    private_norm_top1: float = 0.0
    private_p10_ratio: float = 0.0
    probe_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_cpp_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:cpp|c\+\+|cxx|cc)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        for b in reversed(blocks):
            if "main" in b and ("#include" in b or "int main" in b):
                return b.strip()
        return max(blocks, key=len).strip()
    if "#include" in text:
        return text[text.find("#include"):].strip()
    return text.strip()


def _parse_score_from_stderr(stderr: str, stdout: str = "") -> tuple[int | None, str]:
    combined = (stderr or "") + "\n" + (stdout or "")
    matches = re.findall(r"Score\s*=\s*(-?\d+)", combined)
    if matches:
        sc = int(matches[-1])
        # Extract any error line before Score = 0
        err_lines = [l.strip() for l in (stderr or "").splitlines() if l.strip() and not l.strip().startswith("Score")]
        return sc, (err_lines[-1][:180] if err_lines else "")
    lines = [l.strip() for l in combined.splitlines() if l.strip()]
    return None, (lines[-1][:180] if lines else "No score reported")


def _preexec_limits(mem_bytes: int, core_id: int | None) -> Any:
    def _fn() -> None:
        try:
            # Match AtCoder / official ALE-Bench unlimited stack (bounded by RLIMIT_AS) so large stack DP/DFS never SIGSEGVs
            stack_lim = min(mem_bytes, 512 * 1024 * 1024)
            soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
            new_soft = stack_lim if (hard == resource.RLIM_INFINITY or stack_lim <= hard) else hard
            resource.setrlimit(resource.RLIMIT_STACK, (new_soft, hard))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass
        if core_id is not None:
            try:
                os.sched_setaffinity(0, {core_id})
            except Exception:
                pass
    return _fn


def _kill_pgrp(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        pass


def _run_pgrp(
    cmd: list[str],
    stdin: Any,
    stdout: Any,
    timeout: float,
    mem_bytes: int,
    core_id: int,
) -> tuple[bool, int, bytes, float]:
    """Run cmd in its own process group and hard-kill the ENTIRE group (including reactive children) on timeout/exit."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=stdin,
        stdout=stdout,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=_preexec_limits(mem_bytes, core_id),
    )
    try:
        _, stderr = proc.communicate(timeout=timeout)
        dt = time.perf_counter() - t0
        return False, int(proc.returncode or 0), stderr or b"", dt
    except subprocess.TimeoutExpired:
        _kill_pgrp(proc.pid)
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            pass
        return True, -9, b"", timeout
    finally:
        # Always reap any lingering grandchildren spawned by reactive testers
        _kill_pgrp(proc.pid)


def _run_one_case(
    prob: ALEProblem,
    sol_bin: Path,
    case_idx: int,
    in_file: Path,
    core_id: int,
) -> CaseEval:
    tl = prob.time_limit
    mem_lim = max(prob.memory_limit, 1024 * 1024 * 1024)
    if prob.problem_type == "batch":
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".out", delete=False) as tmp_out:
            out_path = Path(tmp_out.name)
        try:
            with open(in_file, "rb") as fin, open(out_path, "wb") as fout:
                timed_out, rc, stderr_b, dt = _run_pgrp(
                    [str(sol_bin)], fin, fout, tl + 0.20, mem_lim, core_id
                )
            if timed_out:
                return CaseEval(case_idx, False, "TLE", 0, dt, f"Exceeded TL {tl:.1f}s")
            if rc != 0:
                err = stderr_b.decode("utf-8", errors="replace")[-160:].strip()
                return CaseEval(case_idx, False, "RE", 0, dt, f"Exit {rc}: {err}")
            if dt > tl + 0.08:
                return CaseEval(case_idx, False, "TLE", 0, dt, f"Wall {dt:.2f}s > TL {tl:.1f}s")

            # Score using official Rust tester (batch tester takes <in> <out>)
            judge = subprocess.run(
                [str(prob.tester_bin), str(in_file), str(out_path)],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            sc, msg = _parse_score_from_stderr(judge.stderr, judge.stdout)
            if judge.returncode != 0 or sc is None:
                return CaseEval(case_idx, False, "WA", 0, dt, msg or f"Judge rc={judge.returncode}")
            if sc <= 0:
                return CaseEval(case_idx, False, "WA", 0, dt, msg or "Score = 0 (invalid output)")
            return CaseEval(case_idx, True, "AC", sc, dt, "")
        finally:
            out_path.unlink(missing_ok=True)
    else:
        # Reactive: official Rust tester spawns sol_bin and mediates stdin/stdout
        with open(in_file, "rb") as fin:
            timed_out, rc, stderr_b, dt = _run_pgrp(
                [str(prob.tester_bin), str(sol_bin)],
                fin,
                subprocess.DEVNULL,
                tl + 1.8,
                mem_lim + 512 * 1024 * 1024,
                core_id,
            )
        if timed_out:
            return CaseEval(case_idx, False, "TLE", 0, dt, f"Reactive exceeded TL {tl:.1f}s")

        err_txt = stderr_b.decode("utf-8", errors="replace")
        sc, msg = _parse_score_from_stderr(err_txt)
        if dt > tl + 0.6 and (sc is None or sc <= 0):
            return CaseEval(case_idx, False, "TLE", 0, dt, msg or f"Wall {dt:.2f}s")
        if sc is None or sc <= 0:
            verdict = "RE" if rc != 0 else "WA"
            return CaseEval(case_idx, False, verdict, 0, dt, msg or f"rc={rc}")
        return CaseEval(case_idx, True, "AC", sc, dt, "")


class ALEEvaluator:
    """Compiles C++20 candidates and runs official ALE-Bench public_lite / private_lite evaluation."""

    def __init__(self, prob: ALEProblem, n_cores: int = 4) -> None:
        self.prob = prob
        self.n_cores = max(1, min(n_cores, _N_TOTAL_CORES))

    def build_input_structure_probe(self) -> str:
        """H3 Agent 0 diagnostic tool: analyzes the 5 public_lite input files strictly (zero private leakage)."""
        lines = [f"[PUBLIC INPUT STRUCTURE & SCALE PROBE ({len(self.prob.pub_case_files)} public_lite seeds)]"]
        for i, fp in enumerate(self.prob.pub_case_files):
            txt = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            hdr = txt[0][:100] if txt else ""
            row1 = txt[1][:80] if len(txt) > 1 else ""
            lines.append(f"  seed {i}: lines={len(txt)}, bytes={fp.stat().st_size}, header=`{hdr}` | line2=`{row1}`")
        lines.append(
            f"  constraints: type={self.prob.problem_type}, objective={self.prob.score_type}, "
            f"time_limit={self.prob.time_limit:.1f}s, memory={self.prob.memory_limit // (1024*1024)} MiB"
        )
        return "\n".join(lines)

    def _compile(self, code: str, work_dir: Path) -> tuple[Path | None, str]:
        src = work_dir / "solution.cpp"
        bin_p = work_dir / "solution"
        src.write_text(code, encoding="utf-8")
        try:
            res = subprocess.run(
                ["g++", "-O2", "-std=gnu++20", "-march=native", "-pipe", "-o", str(bin_p), str(src)],
                capture_output=True,
                text=True,
                timeout=30.0,
            )
        except subprocess.TimeoutExpired:
            return None, "Compilation timed out (>30s)"
        if res.returncode != 0:
            return None, (res.stderr or res.stdout)[-400:].strip()
        return bin_p, ""

    def evaluate_public(self, code: str, probe_mode: str = "") -> ALEEvalResult:
        chash = hashlib.sha256(f"v2:{self.prob.problem_id}:{probe_mode}:{code}".encode("utf-8")).hexdigest()[:24]
        cache_f = PUB_CACHE_DIR / f"{self.prob.problem_id}_{chash}.json"
        if cache_f.exists():
            try:
                d = json.loads(cache_f.read_text(encoding="utf-8"))
                return ALEEvalResult(
                    compiled=d["compiled"], all_ac=d["all_ac"], ac_count=d["ac_count"],
                    n_cases=d["n_cases"], overall_score=d["overall_score"],
                    mean_ac_score=d["mean_ac_score"], mean_elapsed_s=d["mean_elapsed_s"],
                    max_elapsed_s=d["max_elapsed_s"], compile_error=d.get("compile_error", ""),
                    probe_text=d.get("probe_text", ""),
                )
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix=f"ale_{self.prob.problem_id}_") as td:
            sol_bin, cerr = self._compile(code, Path(td))
            if sol_bin is None:
                return ALEEvalResult(
                    compiled=False, all_ac=False, ac_count=0, n_cases=len(self.prob.pub_case_files),
                    overall_score=0, mean_ac_score=0.0, mean_elapsed_s=0.0, max_elapsed_s=0.0,
                    compile_error=cerr,
                )

            files = self.prob.pub_case_files
            with ThreadPoolExecutor(max_workers=self.n_cores) as pool:
                futs = [
                    pool.submit(_run_one_case_pinned, self.prob, sol_bin, idx, fp)
                    for idx, fp in enumerate(files)
                ]
                cases = [f.result() for f in futs]

        ac_cases = [c for c in cases if c.ac]
        all_ac = len(ac_cases) == len(cases)
        ac_scores = [c.score for c in ac_cases]
        if (not self.prob.allow_non_ac_public) and (not all_ac):
            overall = 0
        else:
            overall = sum(ac_scores)
        mean_sc = float(np.mean(ac_scores)) if ac_scores else 0.0
        mean_t = float(np.mean([c.elapsed_s for c in cases]))
        max_t = float(np.max([c.elapsed_s for c in cases]))

        probe_txt = ""
        if probe_mode == "timing_budget_probe":
            tl = self.prob.time_limit
            headroom_pct = max(0.0, 100.0 * (1.0 - max_t / tl))
            per_s = ", ".join(f"s{c.seed_idx}:{c.elapsed_s*1000:.0f}ms({c.verdict})" for c in cases)
            probe_txt = (
                f"[PER-SEED TIMING & TIME-BUDGET UTILIZATION PROBE | TL={tl*1000:.0f}ms]\n"
                f"  mean_time={mean_t*1000:.0f}ms, max_time={max_t*1000:.0f}ms, unused_time_headroom={headroom_pct:.1f}%\n"
                f"  per_seed: {per_s}\n"
                + (
                    "  DIAGNOSIS: >40% time budget unused! Add a chrono-guarded anytime SA / LNS / beam refinement loop targeting ~88% of TL."
                    if headroom_pct > 40.0
                    else (
                        "  DIAGNOSIS: Running close to/over TL! Tighten inner-loop delta evaluation or add safety margin at 0.90*TL."
                        if max_t > 0.92 * tl
                        else "  DIAGNOSIS: Good time utilization (~80-90% TL). Focus on O(1) incremental delta speed to multiply iterations/sec."
                    )
                )
            )
        elif probe_mode == "seed_forensics_probe":
            # Identify worst seed according to score_type
            if self.prob.score_type == "minimize":
                ordered = sorted(cases, key=lambda c: (0 if not c.ac else 1, -c.score if c.ac else 0))
            else:
                ordered = sorted(cases, key=lambda c: (0 if not c.ac else 1, c.score))
            worst = ordered[0]
            best = ordered[-1]
            spread = (
                (max(ac_scores) / max(min(ac_scores), 1))
                if len(ac_scores) >= 2 and min(ac_scores) > 0
                else 0.0
            )
            per_s = ", ".join(f"s{c.seed_idx}:{c.verdict}={c.score}" for c in cases)
            probe_txt = (
                f"[PER-SEED SCORE VARIANCE & WORST-SEED FORENSICS PROBE]\n"
                f"  per_seed: {per_s}\n"
                f"  AC={len(ac_cases)}/{len(cases)} | best_seed=s{best.seed_idx}({best.score}) | worst_seed=s{worst.seed_idx}({worst.verdict}, score={worst.score}) | max/min_ratio={spread:.2f}x\n"
                f"  worst_seed_judge_msg: {worst.message or 'AC (no violation; inspect why objective lags best seed)'}"
            )

        res_obj = ALEEvalResult(
            compiled=True,
            all_ac=all_ac,
            ac_count=len(ac_cases),
            n_cases=len(cases),
            overall_score=overall,
            mean_ac_score=mean_sc,
            mean_elapsed_s=mean_t,
            max_elapsed_s=max_t,
            cases=cases,
            probe_text=probe_txt,
        )
        try:
            tmp_f = cache_f.with_suffix(f".{os.getpid()}.tmp")
            tmp_f.write_text(json.dumps({
                "compiled": True, "all_ac": all_ac, "ac_count": len(ac_cases),
                "n_cases": len(cases), "overall_score": overall, "mean_ac_score": mean_sc,
                "mean_elapsed_s": mean_t, "max_elapsed_s": max_t, "compile_error": "",
                "probe_text": probe_txt,
            }), encoding="utf-8")
            os.replace(tmp_f, cache_f)
        except Exception:
            pass
        return res_obj

    def evaluate_private(self, code: str) -> ALEEvalResult:
        """Official sealed private_lite evaluation across ALL private_lite seeds + exact Human Elo rating."""
        code_hash = hashlib.sha256(f"{self.prob.problem_id}\n{code}".encode("utf-8")).hexdigest()[:24]
        cache_f = PRIV_CACHE_DIR / f"{self.prob.problem_id}_{code_hash}.json"
        if cache_f.exists():
            d = json.loads(cache_f.read_text(encoding="utf-8"))
            return ALEEvalResult(
                compiled=d["compiled"],
                all_ac=d["all_ac"],
                ac_count=d["ac_count"],
                n_cases=d["n_cases"],
                overall_score=d["overall_score"],
                mean_ac_score=d["mean_ac_score"],
                mean_elapsed_s=d["mean_elapsed_s"],
                max_elapsed_s=d["max_elapsed_s"],
                compile_error=d.get("compile_error", ""),
                private_rank=d["private_rank"],
                private_performance=d["private_performance"],
                private_human_pct=d["private_human_pct"],
                private_norm_top1=d["private_norm_top1"],
                private_p10_ratio=d["private_p10_ratio"],
            )

        with tempfile.TemporaryDirectory(prefix=f"ale_priv_{self.prob.problem_id}_") as td:
            sol_bin, cerr = self._compile(code, Path(td))
            if sol_bin is None:
                last_r = self.prob.standings.n_humans
                return ALEEvalResult(
                    compiled=False, all_ac=False, ac_count=0, n_cases=len(self.prob.priv_case_files),
                    overall_score=0, mean_ac_score=0.0, mean_elapsed_s=0.0, max_elapsed_s=0.0,
                    compile_error=cerr, private_rank=last_r,
                    private_performance=self.prob.rank_perf.get_performance(last_r),
                    private_human_pct=0.0, private_norm_top1=0.0, private_p10_ratio=0.0,
                )

            files = self.prob.priv_case_files
            with ThreadPoolExecutor(max_workers=self.n_cores) as pool:
                futs = [
                    pool.submit(_run_one_case_pinned, self.prob, sol_bin, idx, fp)
                    for idx, fp in enumerate(files)
                ]
                cases = [f.result() for f in futs]

        case_scores = [c.score for c in cases]
        case_ac = [c.ac for c in cases]
        ac_scores = [c.score for c in cases if c.ac]
        rank, perf_rank, overall = self.prob.standings.get_rank_and_score(
            case_scores=case_scores,
            case_ac=case_ac,
            allow_score_non_ac=self.prob.allow_non_ac_private,
        )
        perf = self.prob.rank_perf.get_performance(perf_rank)
        human_pct = max(0.0, min(100.0, 100.0 * (1.0 - (rank - 1) / max(self.prob.standings.n_humans - 1, 1))))
        norm_top1 = float(overall / max(self.prob.standings.top1_score, 1)) if overall > 0 else 0.0

        # Worst-decile robustness ratio (p10 / median for maximize, median / p90 for minimize)
        p10_ratio = 0.0
        if len(ac_scores) >= 10:
            arr = np.asarray(ac_scores, dtype=np.float64)
            med = float(np.median(arr))
            if self.prob.score_type == "minimize":
                p90 = float(np.quantile(arr, 0.90))
                p10_ratio = float(med / max(p90, 1e-9)) if p90 > 0 else 0.0
            else:
                p10 = float(np.quantile(arr, 0.10))
                p10_ratio = float(p10 / max(med, 1e-9)) if med > 0 else 0.0

        res = ALEEvalResult(
            compiled=True,
            all_ac=all(case_ac),
            ac_count=sum(case_ac),
            n_cases=len(cases),
            overall_score=overall,
            mean_ac_score=float(np.mean(ac_scores)) if ac_scores else 0.0,
            mean_elapsed_s=float(np.mean([c.elapsed_s for c in cases])),
            max_elapsed_s=float(np.max([c.elapsed_s for c in cases])),
            private_rank=rank,
            private_performance=perf,
            private_human_pct=human_pct,
            private_norm_top1=norm_top1,
            private_p10_ratio=p10_ratio,
        )
        # Cache compact result (without all 300 CaseEval objects)
        cache_f.write_text(
            json.dumps({k: v for k, v in asdict(res).items() if k != "cases"}),
            encoding="utf-8",
        )
        return res
