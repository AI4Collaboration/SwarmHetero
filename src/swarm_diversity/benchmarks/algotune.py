"""AlgoTune-55 benchmark: vendored loader, bounded Cython precompile, single-core pinned timing, & SwarmAdapter."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import importlib.util
import inspect
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import types
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from swarm_diversity.client import LLMResponse
from swarm_diversity.config import ALGOTUNE_TASKS_DIR, ConditionSpec, RESULTS_DIR, TASKS_BY_NAME, TaskSpec
from swarm_diversity.swarm import (
    SINGLE_THREAD_BLAS_ENV,
    eval_unique_async,
    extract_ast_features,
    parse_swarm_metadata,
    run_subprocess_pgrp,
)

CYTHON_SO_CACHE_DIR = Path("/tmp/bmk_cache/cython_so_cache")
_CYTHON_COMPILE_SEM = threading.Semaphore(max(1, min(2, os.cpu_count() or 2)))
_RE_CY = re.compile(r"```(?:cython|pyx)\s*\n(.*?)```", flags=re.S | re.I)
_RE_PY = re.compile(r"```(?:python|py)\s*\n(.*?)```", flags=re.S | re.I)

_ALGOTUNE_SYSTEM = """You are an autonomous algorithm and high-performance scientific computing researcher competing on AlgoTune.
Produce a Python class `Solver` with method `solve(self, problem)` that:
1. Passes the exact task verifier `is_solution(problem, output)` for ALL valid inputs (including unseen test instances and 2x larger OOD inputs). Never hardcode or overfit.
2. Maximizes single-CPU-core wall-clock speedup over the reference `solve`.

Installed libraries: `numpy`, `scipy`, `numba`, `cython`, `networkx`, `scikit-learn`, `cvxpy`, `ecos`, `highspy`, `ortools`, `pysat`, standard library.
Optional Cython extension: include a ```cython``` block BEFORE your ```python``` block; it compiles automatically as `_fast_ext` (`-O3 -march=native -ffast-math`; add `# distutils: language = c++` or `libcpp` for C++17), and `solver.py` can `import _fast_ext` (compile time and `__init__` excluded from runtime)."""


def _install_shim() -> None:
    if "AlgoTuneTasks.base" in sys.modules:
        return
    pkg = types.ModuleType("AlgoTuneTasks")
    pkg.__path__ = [str(ALGOTUNE_TASKS_DIR)]
    sys.modules["AlgoTuneTasks"] = sys.modules["algotune_tasks"] = pkg
    spec = importlib.util.spec_from_file_location("AlgoTuneTasks.base", ALGOTUNE_TASKS_DIR / "base.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["AlgoTuneTasks.base"] = sys.modules["algotune_tasks.base"] = mod
    spec.loader.exec_module(mod)


def load_algotune_task(task_name: str) -> tuple[Any, str, str]:
    _install_shim()
    base_mod = sys.modules["AlgoTuneTasks.base"]
    tdir = ALGOTUNE_TASKS_DIR / task_name
    py_f = tdir / f"{task_name}.py"
    mname = f"AlgoTuneTasks.{task_name}.{task_name}"
    if mname not in sys.modules:
        spec = importlib.util.spec_from_file_location(mname, py_f)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mname] = mod
        spec.loader.exec_module(mod)
    cls = base_mod.TASK_REGISTRY.get(task_name) or next(
        obj for _, obj in inspect.getmembers(sys.modules[mname], inspect.isclass)
        if issubclass(obj, base_mod.Task) and obj is not base_mod.Task
    )
    desc = (tdir / "description.txt").read_text(encoding="utf-8") if (tdir / "description.txt").exists() else ""
    return cls(), desc, py_f.read_text(encoding="utf-8")


def _strip_generator(src: str) -> str:
    out, skip, ind = [], False, 0
    for ln in src.splitlines():
        st = ln.lstrip()
        ci = len(ln) - len(st)
        if not skip and st.startswith("def generate_problem("):
            skip, ind = True, ci
            out.append(" " * ci + "# [generate_problem hidden during evaluation]")
            continue
        if skip and st and ci <= ind and st.startswith(("def ", "@", "class ")):
            skip = False
        if not skip:
            out.append(ln)
    return "\n".join(out)


def _pin_single_core(core_id: int = 0) -> None:
    os.environ.update(SINGLE_THREAD_BLAS_ENV)
    try:
        avail = sorted(os.sched_getaffinity(0))
        if avail:
            os.sched_setaffinity(0, {avail[core_id % len(avail)]})
    except Exception:
        pass


def _time_callable(fn, arg, repeats: int = 3, do_warmup: bool = True) -> tuple[Any, float]:
    if do_warmup:
        _ = fn(copy.deepcopy(arg))
    best_ns, last = float("inf"), None
    for _ in range(repeats):
        inp = copy.deepcopy(arg)
        t0 = time.perf_counter_ns()
        last = fn(inp)
        best_ns = min(best_ns, time.perf_counter_ns() - t0)
    return last, best_ns / 1e6


def verify_cython_toolchain() -> tuple[bool, str]:
    inc = Path(sysconfig.get_path("include") or "")
    if not (inc / "Python.h").exists():
        return False, f"Missing Python.h under {inc}"
    if shutil.which("g++") is None:
        return False, "Missing g++ compiler"
    return True, f"g++ + {inc / 'Python.h'}"


def build_or_load_dataset_cache(task_spec: TaskSpec, cache_dir: Path | None = None, core_id: int = 0, ref_repeats: int = 4) -> Path:
    cdir = cache_dir or (RESULTS_DIR / "cache")
    cdir.mkdir(parents=True, exist_ok=True)
    cp = cdir / f"{task_spec.name}_n{task_spec.n_base}_ood{task_spec.n_ood}.pkl"
    if cp.exists():
        return cp
    with open(cp.with_suffix(".lock"), "w", encoding="utf-8") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
        if cp.exists():
            return cp
        script = f"""
import copy, os, pickle, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from swarm_diversity.benchmarks.algotune import _pin_single_core, load_algotune_task, _time_callable
from swarm_diversity.config import TASKS_BY_NAME
_pin_single_core({core_id})
sp = TASKS_BY_NAME[{task_spec.name!r}]
task, desc, _ = load_algotune_task(sp.name)
def mk(nv, cnt, s0, rep):
    ps, ms = [], []
    for i in range(cnt):
        p = task.generate_problem(nv, random_seed=s0 + i)
        sol, t = _time_callable(task.solve, p, repeats=rep, do_warmup=(i == 0))
        if not task.is_solution(copy.deepcopy(p), sol): raise RuntimeError(f"Ref failed on {{sp.name}}")
        ps.append((s0 + i, p)); ms.append(t)
    return {{"n": nv, "problems": ps, "ref_ms": ms}}
bundle = {{"task_name": sp.name, "category": sp.category, "n_base": sp.n_base, "n_ood": sp.n_ood, "description": desc,
    "dev": mk(sp.n_base, sp.n_dev, sp.dev_seed_start, {ref_repeats}),
    "test": mk(sp.n_base, sp.n_test, sp.test_seed_start, {ref_repeats}),
    "ood": mk(sp.n_ood, sp.n_ood_eval, sp.ood_seed_start, max(2, {ref_repeats} - 1))}}
with open({str(cp)!r} + ".tmp", "wb") as f: pickle.dump(bundle, f)
os.replace({str(cp)!r} + ".tmp", {str(cp)!r})
for s in ("dev", "test", "ood"):
    sp_p = {str(cp.parent)!r} + "/" + {cp.stem!r} + f"_{{s}}.pkl"
    with open(sp_p + ".tmp", "wb") as fo: pickle.dump(bundle[s], fo, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(sp_p + ".tmp", sp_p)
"""
        env = {**os.environ, **SINGLE_THREAD_BLAS_ENV}
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Dataset cache build failed for {task_spec.name}:\n{proc.stderr[-800:]}")
    return cp


def _ensure_split_cache(cp: Path, split: str) -> Path:
    sp_p = cp.with_name(f"{cp.stem}_{split}.pkl")
    if sp_p.exists():
        return sp_p
    try:
        with open(cp, "rb") as f:
            bundle = pickle.load(f)
        for s in ("dev", "test", "ood"):
            if s in bundle:
                dst = cp.with_name(f"{cp.stem}_{s}.pkl")
                if not dst.exists():
                    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
                    with open(tmp, "wb") as fo:
                        pickle.dump(bundle[s], fo, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, dst)
    except Exception:
        return cp
    return sp_p if sp_p.exists() else cp


def precompile_cython(cython_code: str, timeout_s: float = 90.0) -> tuple[bool, Path | None, str]:
    if not cython_code or not cython_code.strip():
        return True, None, ""
    low = cython_code.lower()
    use_cpp = any(t in low for t in ("// cpp", "language = c++", "language=c++", "libcpp", "cython.operator", 'cdef extern from "<', "cdef extern from '<", "std::"))
    clean = re.sub(r"(?m)^\s*//\s*cpp\b.*$", "# distutils: language = c++", cython_code)
    dig = hashlib.sha256((("cpp:" if use_cpp else "c:") + clean).encode("utf-8")).hexdigest()[:24]
    CYTHON_SO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CYTHON_SO_CACHE_DIR / f"_fast_ext_{dig}.so"
    if cached.exists() and cached.stat().st_size > 1024:
        return True, cached, ""
    with _CYTHON_COMPILE_SEM:
        if cached.exists() and cached.stat().st_size > 1024:
            return True, cached, ""
        td = Path(tempfile.mkdtemp(prefix=f"cy_{dig[:8]}_"))
        try:
            (td / "_fast_ext.pyx").write_text(clean, encoding="utf-8")
            args = ["-O3", "-march=native", "-ffast-math", "-pipe"] + (["-std=c++17"] if use_cpp else [])
            (td / "setup.py").write_text(
                f"from setuptools import setup, Extension\nfrom Cython.Build import cythonize\nimport numpy as np\n"
                f"setup(ext_modules=cythonize([Extension('_fast_ext', ['_fast_ext.pyx'], include_dirs=[np.get_include()], extra_compile_args={args!r}, language={'\"c++\"' if use_cpp else '\"c\"'})], compiler_directives={{'language_level': '3'}}))\n",
                encoding="utf-8",
            )
            p = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=str(td), capture_output=True, text=True, timeout=timeout_s)
            if p.returncode != 0:
                return False, None, (p.stderr or p.stdout)[-1200:]
            sos = list(td.glob("_fast_ext*.so"))
            if not sos:
                return False, None, "Cython build produced no _fast_ext*.so"
            tmp = CYTHON_SO_CACHE_DIR / f"_fast_ext_{dig}.{os.getpid()}.tmp.so"
            shutil.copy2(sos[0], tmp)
            os.replace(tmp, cached)
            return True, cached, ""
        except subprocess.TimeoutExpired:
            return False, None, f"Cython compilation timed out (>{timeout_s:.0f}s)"
        except Exception as exc:
            return False, None, f"Cython compile exception: {type(exc).__name__}: {exc}"
        finally:
            shutil.rmtree(td, ignore_errors=True)


@dataclass
class EvalResult:
    valid: bool
    speedup: float
    mercy_speedup: float
    pass_count: int
    total_count: int
    mean_cand_ms: float
    mean_ref_ms: float
    compile_ok: bool = True
    error_type: str = ""
    error_msg: str = ""
    per_instance_speedups: list[float] = field(default_factory=list)
    eval_wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WORKER = r'''
import copy, importlib.util, json, os, pickle, sys, time, traceback
from pathlib import Path
pl = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out_p = Path(sys.argv[2])
sys.path.insert(0, pl["src_dir"])
from swarm_diversity.benchmarks.algotune import _pin_single_core, load_algotune_task
_pin_single_core(pl.get("core_id", 0))
wd = Path(pl["workdir"]); sys.path.insert(0, str(wd)); os.chdir(wd)
t0_w = time.perf_counter()
def done(d): out_p.write_text(json.dumps(d), encoding="utf-8"); sys.exit(0)
sp = wd / "solver.py"; sp.write_text(pl["solver_code"], encoding="utf-8")
try:
    spec = importlib.util.spec_from_file_location("candidate_solver", sp)
    mod = importlib.util.module_from_spec(spec); sys.modules["candidate_solver"] = mod; spec.loader.exec_module(mod)
    solver = mod.Solver()
except Exception:
    done({"valid": False, "speedup": 0.0, "mercy_speedup": 1.0, "pass_count": 0, "total_count": 0, "mean_cand_ms": 0.0, "mean_ref_ms": 0.0, "compile_ok": False, "error_type": "import_or_init_error", "error_msg": traceback.format_exc()[-1400:], "per_instance_speedups": [], "eval_wall_s": time.perf_counter() - t0_w})
task, _, _ = load_algotune_task(pl["task_name"])
sc = pl.get("split_cache_path")
split = pickle.load(open(sc, "rb")) if (sc and os.path.exists(sc)) else pickle.load(open(pl["cache_path"], "rb"))[pl["split"]]
probs, refs, reps = split["problems"], split["ref_ms"], int(pl.get("repeats", 3))
try:
    _ = solver.solve(copy.deepcopy(probs[0][1]))
except Exception:
    done({"valid": False, "speedup": 0.0, "mercy_speedup": 1.0, "pass_count": 0, "total_count": len(probs), "mean_cand_ms": 0.0, "mean_ref_ms": sum(refs)/max(1,len(refs)), "compile_ok": True, "error_type": "runtime_error", "error_msg": traceback.format_exc()[-1400:], "per_instance_speedups": [], "eval_wall_s": time.perf_counter() - t0_w})
ok_n, cms, sps, et, em = 0, [], [], "", ""
for idx, ((seed, pr), rms) in enumerate(zip(probs, refs)):
    try:
        out = solver.solve(copy.deepcopy(pr))
        if not bool(task.is_solution(copy.deepcopy(pr), out)):
            if not et: et, em = "verification_failed", f"Failed task.is_solution on {pl['split']} #{idx} (seed={seed}) type={type(out).__name__}"
            continue
        ok_n += 1; bns = float("inf")
        for _ in range(reps):
            pc = copy.deepcopy(pr); t0 = time.perf_counter_ns(); _ = solver.solve(pc); dt = time.perf_counter_ns() - t0
            bns = min(bns, dt)
            if dt / 1e6 > max(1500.0, 12.0 * rms): break
        cm = max(bns / 1e6, 1e-4); cms.append(cm); sps.append(rms / cm)
    except Exception:
        if not et: et, em = "runtime_error", f"Exception on {pl['split']} #{idx}:\n{traceback.format_exc()[-1000:]}"
all_ok = ok_n == len(probs) and len(cms) == len(probs)
sp_val = float(sum(refs) / sum(cms)) if (all_ok and sum(cms) > 0) else 0.0
done({"valid": all_ok, "speedup": sp_val, "mercy_speedup": max(1.0, sp_val) if all_ok else 1.0, "pass_count": ok_n, "total_count": len(probs), "mean_cand_ms": sum(cms)/len(cms) if cms else 0.0, "mean_ref_ms": sum(refs)/max(1,len(refs)), "compile_ok": True, "error_type": et, "error_msg": em, "per_instance_speedups": sps, "eval_wall_s": time.perf_counter() - t0_w})
'''


def evaluate_solver(
    task_name: str, solver_code: str, cython_code: str = "", split: str = "dev", repeats: int = 3,
    core_id: int = 0, timeout_s: float = 45.0, cache_dir: Path | None = None, precompiled_so: Path | None = None,
) -> EvalResult:
    spec = TASKS_BY_NAME[task_name]
    cp = build_or_load_dataset_cache(spec, cache_dir=cache_dir, core_id=core_id)
    scp = _ensure_split_cache(cp, split)
    so = precompiled_so
    if so is None and cython_code.strip():
        ok, so, cerr = precompile_cython(cython_code)
        if not ok:
            return EvalResult(False, 0.0, 1.0, 0, 0, 0.0, 0.0, compile_ok=False, error_type="cython_compile_error", error_msg=cerr)
    td = Path(tempfile.mkdtemp(prefix=f"at_{task_name}_"))
    try:
        wd = td / "work"; wd.mkdir()
        if so is not None and so.exists():
            try:
                os.link(so, wd / "_fast_ext.so")
            except OSError:
                shutil.copy2(so, wd / "_fast_ext.so")
        wp, pp, rp = td / "w.py", td / "p.json", td / "r.json"
        wp.write_text(_WORKER, encoding="utf-8")
        pp.write_text(json.dumps({
            "src_dir": str(Path(__file__).resolve().parents[2]), "task_name": task_name, "workdir": str(wd),
            "cache_path": str(cp), "split_cache_path": str(scp), "split": split, "repeats": repeats, "core_id": core_id, "solver_code": solver_code,
        }), encoding="utf-8")
        t0 = time.perf_counter()
        to, rc, out, err = run_subprocess_pgrp([sys.executable, str(wp), str(pp), str(rp)], timeout=timeout_s, env={**os.environ, **SINGLE_THREAD_BLAS_ENV})
        if to:
            return EvalResult(False, 0.0, 1.0, 0, spec.n_dev if split == "dev" else spec.n_test, 0.0, 0.0, True, "timeout", f"Timeout >{timeout_s:.0f}s", eval_wall_s=time.perf_counter() - t0)
        if rp.exists():
            return EvalResult(**json.loads(rp.read_text(encoding="utf-8")))
        return EvalResult(False, 0.0, 1.0, 0, spec.n_dev if split == "dev" else spec.n_test, 0.0, 0.0, False, "subprocess_crash", (err or out or f"rc={rc}")[-1200:], eval_wall_s=time.perf_counter() - t0)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def extract_python_and_cython(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    cy = max(_RE_CY.findall(text), key=len).strip() if _RE_CY.findall(text) else ""
    pys = _RE_PY.findall(text)
    py = next((b.strip() for b in reversed(pys) if "class Solver" in b), max(pys, key=len).strip() if pys else "")
    return py, cy


class AlgoTuneAdapter:
    system_prompt = _ALGOTUNE_SYSTEM
    code_lang = "python"
    score_key = "dev_speedup"
    valid_key = "dev_valid"
    higher_is_better = True
    code_feat_fn = staticmethod(extract_ast_features)

    def __init__(self, task_name: str, eval_lock: asyncio.Lock, dev_cache: OrderedDict[tuple[str, str], EvalResult],
                 cpu_core: int = 0, dev_repeats: int = 2, test_repeats: int = 3, ood_repeats: int = 2, cache_dir: Path | None = None) -> None:
        self.task_name = task_name
        self.spec = TASKS_BY_NAME[task_name]
        self.eval_lock = eval_lock
        self.dev_cache = dev_cache
        self.cpu_core = cpu_core
        self.dev_repeats, self.test_repeats, self.ood_repeats = dev_repeats, test_repeats, ood_repeats
        self.cache_dir = cache_dir or (RESULTS_DIR / "cache")

    def task_header(self) -> str:
        _, desc, src = load_algotune_task(self.task_name)
        return f"## AlgoTune Task: `{self.task_name}` ({self.spec.category})\n### Problem Description\n{desc.strip()[:2600]}\n\n### Reference Implementation (`solve`)\n```python\n{_strip_generator(src)[:4000]}\n```"

    def rank_key(self, step: dict[str, Any]) -> float:
        return float(step.get("dev_speedup", 1.0)) if step.get("dev_valid") else -1e9

    def turn_suffix(self) -> str:
        return ""

    async def eval_round(self, round_idx: int, round_models: list[str], resps: list[LLMResponse]) -> list[dict[str, Any]]:
        parsed = [(a, round_models[a], r, *extract_python_and_cython(r.content)) for a, r in enumerate(resps)]
        cy_keys = [cy if (py and cy) else "" for _, _, _, py, cy in parsed]
        cy_res = await eval_unique_async(cy_keys, lambda cy: asyncio.to_thread(precompile_cython, cy) if cy else asyncio.sleep(0, result=(True, None, "")))
        steps = []
        for (a, mid, r, py, cy), (cy_ok, cy_so, cy_err) in zip(parsed, cy_res):
            meta = parse_swarm_metadata(r.content, has_code=bool(py))
            if not py:
                valid, sp, err, sline = False, 1.0, r.error or "No code (coordinate_only)", ""
            elif not cy_ok:
                valid, sp, err, sline = False, 1.0, cy_err, ""
            else:
                ck = (self.task_name, hashlib.sha256((py + "\0" + cy).encode("utf-8")).hexdigest()[:24])
                ev = self.dev_cache.get(ck)
                if ev is not None:
                    self.dev_cache.move_to_end(ck)
                else:
                    async with self.eval_lock:
                        ev = self.dev_cache.get(ck)
                        if ev is None:
                            ev = await asyncio.to_thread(evaluate_solver, self.task_name, py, "" if cy_so else cy, "dev", self.dev_repeats, self.cpu_core, 45.0, self.cache_dir, cy_so)
                            self.dev_cache[ck] = ev
                            self.dev_cache.move_to_end(ck)
                            if len(self.dev_cache) > 2048:
                                self.dev_cache.popitem(last=False)
                valid, sp = bool(ev.valid), float(ev.speedup) if (ev.valid and math.isfinite(ev.speedup)) else 1.0
                err, sline = r.error or ev.error_msg, f"cython={'yes' if cy else 'no'}" if valid else ""
            steps.append({
                "round_idx": round_idx, "agent_idx": a, "model_short_id": mid, "action": meta.action,
                "parent_agents": meta.parent_agents, "raw_parents": meta.raw_parents, "board_note": meta.board_note,
                "code": py, "cython_code": cy, "dev_valid": valid, "dev_speedup": sp, "error": err[:260],
                "summary_line": sline, "estimated_usd": r.estimated_usd, "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens, "reasoning_tokens": r.reasoning_tokens,
                "latency_s": r.latency_s, "finish_reason": r.finish_reason, "provider": r.provider,
            })
        return steps

    async def finalize(self, cond: ConditionSpec, steps: list[dict[str, Any]], best: dict[str, Any] | None, emergent: dict[str, Any], wall_s: float) -> dict[str, Any]:
        tv, ts, ov, os_ = False, 1.0, False, 1.0
        if best and best.get("dev_valid") and best.get("code"):
            _, so, _ = await asyncio.to_thread(precompile_cython, best.get("cython_code") or "")
            async with self.eval_lock:
                et = await asyncio.to_thread(evaluate_solver, self.task_name, best["code"], "" if so else (best.get("cython_code") or ""), "test", self.test_repeats, self.cpu_core, 45.0, self.cache_dir, so)
                eo = await asyncio.to_thread(evaluate_solver, self.task_name, best["code"], "" if so else (best.get("cython_code") or ""), "ood", self.ood_repeats, self.cpu_core, 45.0, self.cache_dir, so)
            tv, ts = bool(et.valid), float(et.speedup) if et.valid else 1.0
            ov, os_ = bool(eo.valid), float(eo.speedup) if eo.valid else 1.0
        return {
            "benchmark": "algotune", "task_name": self.task_name, "category": self.spec.category,
            "condition_id": cond.condition_id, "k_families": cond.k_families, "swarm_size": cond.swarm_size,
            "mode": cond.mode, "roster": list(cond.round_roster or cond.roster), "rounds": cond.rounds,
            "total_calls": len(steps), "total_usd": sum(s["estimated_usd"] for s in steps), "wall_time_s": wall_s,
            "best_dev_valid": bool(best and best.get("dev_valid")), "best_dev_speedup": best["dev_speedup"] if best else 1.0,
            "best_valid_test": tv, "test_speedup": ts, "best_valid_ood": ov, "ood_speedup": os_,
            "best_agent_idx": best["agent_idx"] if best else -1, "best_round_idx": best["round_idx"] if best else -1,
            "best_model": best["model_short_id"] if best else "", "emergent": emergent, "steps": steps,
        }
