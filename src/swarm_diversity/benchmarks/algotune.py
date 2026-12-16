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
import sys
import sysconfig
import tempfile
import threading
import time
import traceback
import types
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from swarm_diversity.client import LLMResponse
from swarm_diversity.config import ALGOTUNE_TASKS_DIR, ConditionSpec, TASKS_BY_NAME, TaskSpec
from swarm_diversity.fork_eval import ForkWorkerPool, fast_temp_dir
from swarm_diversity.swarm import (
    SINGLE_THREAD_BLAS_ENV,
    best_steps_by_agent,
    candidate_env,
    extract_ast_features,
    parse_swarm_metadata,
    run_subprocess_pgrp,
)

CYTHON_SO_CACHE_DIR = Path("/tmp/bmk_cache/cython_so_cache")
ALGOTUNE_DATASET_CACHE_DIR = Path("/tmp/bmk_cache/algotune_cache")
_AT_POOL = ForkWorkerPool(max_total_servers=16)
_CYTHON_COMPILE_SEM = threading.Semaphore(max(1, min(2, os.cpu_count() or 2)))
_TIMING_PROTOCOL = "fresh_v2"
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


@lru_cache(maxsize=128)
def _task_text(task_name: str) -> tuple[str, str]:
    folder = ALGOTUNE_TASKS_DIR / task_name
    desc = folder / "description.txt"
    return (desc.read_text(encoding="utf-8") if desc.exists() else "",
            (folder / f"{task_name}.py").read_text(encoding="utf-8"))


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
    return cls(), *_task_text(task_name)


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


def _time_callable(fn, arg) -> tuple[Any, float]:
    """Measure one solve, excluding the defensive copy and subsequent verification."""
    inp = copy.deepcopy(arg)
    t0 = time.perf_counter_ns()
    output = fn(inp)
    return output, max((time.perf_counter_ns() - t0) / 1e6, 1e-4)


def verify_cython_toolchain() -> tuple[bool, str]:
    missing = [name for name in ("Cython", "setuptools") if importlib.util.find_spec(name) is None]
    if missing:
        return False, f"Missing {', '.join(missing)}. Install the algotune extra before launching."
    inc = Path(sysconfig.get_path("include") or "")
    if not (inc / "Python.h").exists():
        return False, f"Missing Python.h under {inc}"
    if shutil.which("g++") is None:
        return False, "Missing g++ compiler"
    return True, f"g++ + {inc / 'Python.h'}"


def _split_specs(sp: TaskSpec, repeats: int) -> dict[str, tuple[int, int, int]]:
    # A repeat is another batch of independent inputs, never a retry on the same input.
    if repeats < 1:
        raise ValueError("AlgoTune repeats must be positive")
    return {
        "dev": (sp.n_base, sp.n_dev * repeats, sp.dev_seed_start),
        "test": (sp.n_base, sp.n_test * repeats, sp.test_seed_start),
        "ood": (sp.n_ood, sp.n_ood_eval * repeats, sp.ood_seed_start),
    }


def _split_path(cp: Path, split: str) -> Path:
    return cp.with_name(f"{cp.stem}_{split}.pkl")


def _write_dataset_cache(sp: TaskSpec, cp: Path, repeats: int) -> None:
    task, _, _ = load_algotune_task(sp.name)
    splits = _split_specs(sp, repeats)
    seen: set[bytes] = set()

    def fresh(n: int, seed: int) -> tuple[int, Any]:
        # Different seeds can still yield identical problems (e.g. fixed special cases).
        for _ in range(16):
            problem = task.generate_problem(n, random_seed=seed)
            digest = hashlib.sha256(pickle.dumps(problem, protocol=pickle.HIGHEST_PROTOCOL)).digest()
            if digest not in seen:
                seen.add(digest)
                return seed, problem
            seed += 1_000_003
        raise RuntimeError(f"Cannot generate enough distinct problems for {sp.name}")

    def make_split(split, n, count, start):
        warmup = fresh(n, start + 100_000)
        task.solve(copy.deepcopy(warmup[1]))
        problems, ref_ms = [], []
        for i in range(count):
            seed, problem = fresh(n, start + i)
            output, ms = _time_callable(task.solve, problem)
            if not task.is_solution(copy.deepcopy(problem), output):
                raise RuntimeError(f"Reference failed on {sp.name} {split} seed={seed}")
            problems.append((seed, problem))
            ref_ms.append(ms)
        return {"task_name": sp.name, "split": split, "n": n, "warmup": warmup,
                "problems": problems, "ref_ms": ref_ms}

    # Only one potentially large split in memory at a time. The manifest
    # replaces the redundant full dataset copy and is published last.
    with tempfile.TemporaryDirectory(dir=cp.parent) as td:
        for name, spec in splits.items():
            with (Path(td) / name).open("wb") as f:
                pickle.dump(make_split(name, *spec), f, protocol=pickle.HIGHEST_PROTOCOL)
        for name in splits:
            (Path(td) / name).replace(_split_path(cp, name))
        ready = Path(td) / "manifest"
        ready.write_text(json.dumps({"task": sp.name, "timing_protocol": _TIMING_PROTOCOL, "splits": splits}))
        ready.replace(cp)


@lru_cache(maxsize=128)
def _dataset_key(task_spec: TaskSpec) -> str:
    src = ALGOTUNE_TASKS_DIR / task_spec.name / f"{task_spec.name}.py"
    return hashlib.sha256(json.dumps(asdict(task_spec), sort_keys=True).encode() + src.read_bytes()).hexdigest()[:16]


def build_or_load_dataset_cache(task_spec: TaskSpec, cache_dir: Path | None = None, core_id: int = 0, ref_repeats: int = 1) -> Path:
    cdir = (cache_dir or ALGOTUNE_DATASET_CACHE_DIR).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    key = _dataset_key(task_spec)
    cp = cdir / f"{task_spec.name}_{_TIMING_PROTOCOL}_{key}_r{ref_repeats}_c{core_id}.json"
    paths = [cp, *(_split_path(cp, s) for s in _split_specs(task_spec, ref_repeats))]
    if all(p.is_file() for p in paths):
        return cp
    with cp.with_suffix(".lock").open("a") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
        if all(p.is_file() for p in paths):
            return cp
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
from swarm_diversity.benchmarks.algotune import _pin_single_core, _write_dataset_cache
from swarm_diversity.config import TaskSpec
_pin_single_core({core_id!r})
_write_dataset_cache(TaskSpec(**{asdict(task_spec)!r}), Path({str(cp)!r}), {ref_repeats!r})
"""
        timeout, rc, _, err = run_subprocess_pgrp([sys.executable, "-c", script], timeout=300, env=candidate_env())
        if timeout or rc or not all(p.is_file() for p in paths):
            raise RuntimeError(f"Dataset cache build failed for {task_spec.name}:\n{'timeout' if timeout else err[-800:]}")
    return cp


def precompile_cython(cython_code: str, timeout_s: float = 90.0) -> tuple[bool, Path | None, str]:
    if not cython_code or not cython_code.strip():
        return True, None, ""
    low = cython_code.lower()
    use_cpp = any(t in low for t in ("// cpp", "language = c++", "language=c++", "libcpp", "cython.operator", 'cdef extern from "<', "cdef extern from '<", "std::"))
    clean = re.sub(r"(?m)^\s*//\s*cpp\b.*$", "# distutils: language = c++", cython_code)
    language = "c++" if use_cpp else "c"
    dig = hashlib.sha256(f"{sysconfig.get_config_var('SOABI')}:{language}:{clean}".encode()).hexdigest()[:24]
    CYTHON_SO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CYTHON_SO_CACHE_DIR / f"_fast_ext_{dig}.so"
    err_cached = CYTHON_SO_CACHE_DIR / f"_fast_ext_{dig}.err"
    if cached.exists() and cached.stat().st_size > 1024:
        return True, cached, ""
    if err_cached.is_file():
        return False, None, err_cached.read_text(encoding="utf-8")
    with cached.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if cached.exists() and cached.stat().st_size > 1024:
            return True, cached, ""
        if err_cached.is_file():
            return False, None, err_cached.read_text(encoding="utf-8")
        td = Path(tempfile.mkdtemp(prefix=f"cy_{dig[:8]}_", dir=CYTHON_SO_CACHE_DIR))
        try:
            (td / "_fast_ext.pyx").write_text(clean, encoding="utf-8")
            args = ["-O3", "-march=native", "-ffast-math", "-pipe"] + (["-std=c++17"] if use_cpp else [])
            (td / "setup.py").write_text(
                f"from setuptools import setup, Extension\nfrom Cython.Build import cythonize\nimport numpy as np\n"
                f"setup(ext_modules=cythonize([Extension('_fast_ext', ['_fast_ext.pyx'], include_dirs=[np.get_include()], extra_compile_args={args!r}, language={language!r})], compiler_directives={{'language_level': '3'}}))\n",
                encoding="utf-8",
            )
            with _CYTHON_COMPILE_SEM:
                timeout, rc, out, err = run_subprocess_pgrp(
                    [sys.executable, "setup.py", "build_ext", "--inplace"], cwd=td, timeout=timeout_s, env=candidate_env(),
                )
            if timeout:
                return False, None, f"Cython compilation timed out (>{timeout_s:.0f}s)"
            if rc:
                msg = (err or out)[-1200:]
                if rc < 0 or "Killed" in msg or "No space left" in msg:
                    return False, None, msg
                try:
                    tmp_e = td / "_err.tmp"
                    tmp_e.write_text(msg, encoding="utf-8")
                    tmp_e.replace(err_cached)
                except OSError:
                    pass
                return False, None, msg
            sos = list(td.glob("_fast_ext*.so"))
            if not sos:
                return False, None, "Cython build produced no _fast_ext*.so"
            sos[0].replace(cached)
            return True, cached, ""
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


def _evaluate_split(task, solver, data: dict[str, Any]) -> EvalResult:
    split, problems, refs = data["split"], data["problems"], data["ref_ms"]
    total = len(problems)
    if not total or len(refs) != total or not all(math.isfinite(t) and t > 0 for t in refs):
        raise ValueError(f"Invalid reference timings for {split}")
    mean_ref = sum(refs) / total
    blobs = data.get("_blobs")
    w_blob = data.get("_warmup_blob")
    try:
        # Allow one untimed JIT/import warmup on a disjoint instance of the same size.
        solver.solve(pickle.loads(w_blob) if w_blob is not None else copy.deepcopy(data["warmup"][1]))
    except Exception:
        return EvalResult(False, 0.0, 1.0, 0, total, 0.0, mean_ref,
                          error_type="runtime_error", error_msg=traceback.format_exc()[-1400:])

    times, speedups = [], []
    error_type = error_msg = ""
    for idx, ((seed, problem), ref_ms) in enumerate(zip(problems, refs)):
        blob = blobs[idx] if blobs is not None else None
        try:
            inp = pickle.loads(blob) if blob is not None else copy.deepcopy(problem)
            t0 = time.perf_counter_ns()
            output = solver.solve(inp)
            ms = max((time.perf_counter_ns() - t0) / 1e6, 1e-4)
            ver_inp = pickle.loads(blob) if blob is not None else copy.deepcopy(problem)
            if not task.is_solution(ver_inp, output):
                error_type = "verification_failed"
                error_msg = f"Failed task.is_solution on {split} #{idx} (seed={seed}) type={type(output).__name__}"
                break
            times.append(ms)
            speedups.append(ref_ms / ms)
        except Exception:
            error_type = "runtime_error"
            error_msg = f"Exception on {split} #{idx}:\n{traceback.format_exc()[-1000:]}"
            break

    valid = len(times) == total
    speedup = sum(refs) / sum(times) if valid else 0.0
    return EvalResult(valid, speedup, max(1.0, speedup), len(times), total,
                      sum(times) / len(times) if times else 0.0, mean_ref,
                      error_type=error_type, error_msg=error_msg, per_instance_speedups=speedups)


_AT_ENGINE = r'''
import importlib.util, os, pickle, sys, time, traceback
from pathlib import Path

def init_server(args):
    sys.path.insert(0, args["src_dir"])
    from swarm_diversity.benchmarks.algotune import EvalResult, _evaluate_split, _pin_single_core, load_algotune_task
    _pin_single_core(args.get("core_id", 0))
    task, _, _ = load_algotune_task(args["task_name"])
    with open(args["split_cache_path"], "rb") as f:
        data = pickle.load(f)
    if data["task_name"] != args["task_name"] or data["split"] != args["split"] or len(data["problems"]) != args["count"]:
        raise ValueError("Mismatched AlgoTune split cache")
    # The warm server only needs one representation of each problem. Each
    # child materializes separate candidate and verifier inputs outside timing.
    data["_warmup_blob"] = pickle.dumps(data.pop("warmup")[1], protocol=pickle.HIGHEST_PROTOCOL)
    data["_blobs"] = [pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL) for _, p in data["problems"]]
    data["problems"] = [(seed, None) for seed, _ in data["problems"]]
    return {"task": task, "data": data, "count": args["count"], "EvalResult": EvalResult, "_evaluate_split": _evaluate_split}

def handle_request(pl, ctx):
    t0_w = time.perf_counter()
    wd = Path(pl["workdir"]); sys.path.insert(0, str(wd)); os.chdir(wd)
    sp = wd / "solver.py"; sp.write_text(pl["solver_code"], encoding="utf-8")
    try:
        spec = importlib.util.spec_from_file_location("candidate_solver", sp)
        mod = importlib.util.module_from_spec(spec); sys.modules["candidate_solver"] = mod; spec.loader.exec_module(mod)
        solver = mod.Solver()
    except Exception:
        result = ctx["EvalResult"](False, 0.0, 1.0, 0, ctx["count"], 0.0, 0.0, compile_ok=False,
                                   error_type="import_or_init_error", error_msg=traceback.format_exc()[-1400:])
    else:
        result = ctx["_evaluate_split"](ctx["task"], solver, ctx["data"])
    result.eval_wall_s = time.perf_counter() - t0_w
    return result.to_dict()
'''

_WORKER = _AT_ENGINE + r'''
import json
pl = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ctx = init_server(pl)
Path(sys.argv[2]).write_text(json.dumps(handle_request(pl, ctx)), encoding="utf-8")
'''


def evaluate_solver(
    task_name: str, solver_code: str, cython_code: str = "", split: str = "dev", repeats: int = 1,
    core_id: int = 0, timeout_s: float = 45.0, cache_dir: Path | None = None, precompiled_so: Path | None = None,
) -> EvalResult:
    """Score `repeats` independent batches of the configured split, once per problem."""
    spec = TASKS_BY_NAME[task_name]
    _, count, _ = _split_specs(spec, repeats)[split]
    cp = build_or_load_dataset_cache(spec, cache_dir=cache_dir, core_id=core_id, ref_repeats=repeats)
    scp = _split_path(cp, split)
    so = precompiled_so
    if so is None and cython_code.strip():
        ok, so, cerr = precompile_cython(cython_code)
        if not ok:
            return EvalResult(False, 0.0, 1.0, 0, 0, 0.0, 0.0, compile_ok=False, error_type="cython_compile_error", error_msg=cerr)
    # Reuse prepared inputs and binaries, never a prior launch's measured time.
    stat = scp.stat()
    # A shared object must be loadable even where /dev/shm is mounted noexec.
    tmp_base = fast_temp_dir("swarm_at") if so is None else None
    td = Path(tempfile.mkdtemp(prefix=f"at_{task_name}_", dir=tmp_base))
    try:
        wd = td / "work"; wd.mkdir()
        if so is not None and so.exists():
            shutil.copy2(so, wd / "_fast_ext.so")
        src_dir = str(Path(__file__).resolve().parents[2])
        if ForkWorkerPool.enabled():
            init_args = {
                "src_dir": src_dir, "task_name": task_name, "split_cache_path": str(scp),
                "split": split, "count": count, "core_id": core_id,
            }
            t0 = time.perf_counter()
            resp = _AT_POOL.evaluate(
                ("algotune", task_name, str(scp), split, core_id, stat.st_ino, stat.st_ctime_ns),
                _AT_ENGINE, init_args, {"workdir": str(wd), "solver_code": solver_code}, timeout=timeout_s,
            )
            if resp.get("timeout"):
                return EvalResult(False, 0.0, 1.0, 0, count, 0.0, 0.0, True, "timeout", f"Timeout >{timeout_s:.0f}s", eval_wall_s=time.perf_counter() - t0)
            if not resp.get("ok"):
                return EvalResult(False, 0.0, 1.0, 0, count, 0.0, 0.0, False, "subprocess_crash", str(resp.get("error", "crash"))[-1200:], eval_wall_s=time.perf_counter() - t0)
            return EvalResult(**resp["result"])

        wp, pp, rp = td / "w.py", td / "p.json", td / "r.json"
        wp.write_text(_WORKER, encoding="utf-8")
        pp.write_text(json.dumps({
            "src_dir": src_dir, "task_name": task_name, "workdir": str(wd),
            "split_cache_path": str(scp), "split": split, "count": count, "core_id": core_id, "solver_code": solver_code,
        }), encoding="utf-8")
        t0 = time.perf_counter()
        to, rc, out, err = run_subprocess_pgrp([sys.executable, str(wp), str(pp), str(rp)], timeout=timeout_s, env=candidate_env())
        if to:
            return EvalResult(False, 0.0, 1.0, 0, count, 0.0, 0.0, True, "timeout", f"Timeout >{timeout_s:.0f}s", eval_wall_s=time.perf_counter() - t0)
        if not rc and rp.exists():
            return EvalResult(**json.loads(rp.read_text(encoding="utf-8")))
        return EvalResult(False, 0.0, 1.0, 0, count, 0.0, 0.0, False, "subprocess_crash", (err or out or f"rc={rc}")[-1200:], eval_wall_s=time.perf_counter() - t0)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def extract_python_and_cython(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    cy = max(_RE_CY.findall(text), key=len, default="").strip()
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
                 cpu_core: int = 0, dev_repeats: int = 1, test_repeats: int = 1, ood_repeats: int = 1, cache_dir: Path | None = None) -> None:
        self.task_name = task_name
        self.spec = TASKS_BY_NAME[task_name]
        self.eval_lock = eval_lock
        self.dev_cache = dev_cache
        self.cpu_core = cpu_core
        self.dev_repeats, self.test_repeats, self.ood_repeats = dev_repeats, test_repeats, ood_repeats
        self.cache_dir = cache_dir or ALGOTUNE_DATASET_CACHE_DIR

    def task_header(self) -> str:
        desc, src = _task_text(self.task_name)
        return f"## AlgoTune Task: `{self.task_name}` ({self.spec.category})\n### Problem Description\n{desc.strip()[:2600]}\n\n### Reference Implementation (`solve`)\n```python\n{_strip_generator(src)[:4000]}\n```"

    def rank_key(self, step: dict[str, Any]) -> float:
        return float(step.get("dev_speedup", 1.0)) if step.get("dev_valid") else -1e9

    def turn_suffix(self) -> str:
        return ""

    async def _eval_candidate(self, py: str, cy: str, cy_so: Path | None) -> EvalResult:
        ck = (self.task_name, hashlib.sha256(f"{self.dev_repeats}:{self.cpu_core}:{py}\0{cy}".encode()).hexdigest()[:24])
        ev = self.dev_cache.get(ck)
        if ev is not None:
            self.dev_cache.move_to_end(ck)
            return ev
        async with self.eval_lock:
            ev = self.dev_cache.get(ck)
            if ev is None:
                ev = await asyncio.to_thread(evaluate_solver, self.task_name, py, "" if cy_so else cy, "dev", self.dev_repeats, self.cpu_core, 45.0, self.cache_dir, cy_so)
                if ev.error_type in ("timeout", "subprocess_crash"):
                    return ev
                self.dev_cache[ck] = ev
                self.dev_cache.move_to_end(ck)
                if len(self.dev_cache) > 2048:
                    self.dev_cache.popitem(last=False)
        return ev

    async def eval_one(self, round_idx: int, agent_idx: int, mid: str, r: LLMResponse, inflight: dict[Any, asyncio.Task]) -> dict[str, Any]:
        py, cy = extract_python_and_cython(r.content)
        meta = parse_swarm_metadata(r.content, has_code=bool(py))
        if not py:
            valid, sp, err, sline = False, 1.0, r.error or "No code (coordinate_only)", ""
        else:
            cy_ok, cy_so, cy_err = True, None, ""
            if cy:
                ck_cy = ("cy", cy)
                t_cy = inflight.get(ck_cy)
                if t_cy is None:
                    t_cy = asyncio.create_task(asyncio.to_thread(precompile_cython, cy))
                    inflight[ck_cy] = t_cy
                cy_ok, cy_so, cy_err = await t_cy
            if not cy_ok:
                valid, sp, err, sline = False, 1.0, cy_err, ""
            else:
                ck_ev = ("ev", py, cy)
                t_ev = inflight.get(ck_ev)
                if t_ev is None:
                    t_ev = asyncio.create_task(self._eval_candidate(py, cy, cy_so))
                    inflight[ck_ev] = t_ev
                ev = await t_ev
                valid, sp = bool(ev.valid), float(ev.speedup) if (ev.valid and math.isfinite(ev.speedup)) else 1.0
                err, sline = r.error or ev.error_msg, f"cython={'yes' if cy else 'no'}" if valid else ""
        return {
            "round_idx": round_idx, "agent_idx": agent_idx, "model_short_id": mid, "action": meta.action,
            "parent_agents": meta.parent_agents, "raw_parents": meta.raw_parents, "board_note": meta.board_note,
            "code": py, "cython_code": cy, "dev_valid": valid, "dev_speedup": sp, "error": err[:260],
            "summary_line": sline, "estimated_usd": r.estimated_usd, "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens, "reasoning_tokens": r.reasoning_tokens,
            "cached_tokens": r.cached_tokens, "latency_s": r.latency_s, "finish_reason": r.finish_reason, "provider": r.provider,
        }

    async def finalize(self, cond: ConditionSpec, steps: list[dict[str, Any]], best: dict[str, Any] | None, emergent: dict[str, Any], wall_s: float) -> dict[str, Any]:
        tv, ts, ov, os_ = False, 1.0, False, 1.0
        agent_bests = best_steps_by_agent(steps, len(cond.roster), self.valid_key, self.rank_key)
        unique_cy = list(dict.fromkeys(
            cy for s in (best, *agent_bests) if s and s.get("dev_valid") and (cy := (s.get("cython_code") or "").strip())
        ))
        cy_built = await asyncio.gather(*(asyncio.to_thread(precompile_cython, cy) for cy in unique_cy))
        cy_map = {cy: res[1] for cy, res in zip(unique_cy, cy_built)}
        seen: dict[tuple[str, str], tuple[bool, float]] = {}
        if best and best.get("dev_valid") and best.get("code"):
            cy_b = (best.get("cython_code") or "").strip()
            so = cy_map.get(cy_b)
            async with self.eval_lock:
                et = await asyncio.to_thread(evaluate_solver, self.task_name, best["code"], "" if so else cy_b, "test", self.test_repeats, self.cpu_core, 45.0, self.cache_dir, so)
                eo = await asyncio.to_thread(evaluate_solver, self.task_name, best["code"], "" if so else cy_b, "ood", self.ood_repeats, self.cpu_core, 45.0, self.cache_dir, so)
            tv, ts = bool(et.valid), float(et.speedup) if et.valid else 1.0
            ov, os_ = bool(eo.valid), float(eo.speedup) if eo.valid else 1.0
            seen[(best["code"], cy_b)] = (ov, os_)
        per_agent = []
        for a, ba in enumerate(agent_bests):
            if ba is None:
                per_agent.append({
                    "agent_idx": a, "model": cond.roster[a], "dev_valid": False,
                    "dev_score": None, "round_idx": -1, "ood_valid": False, "ood_score": 1.0,
                })
                continue
            cy_a = (ba.get("cython_code") or "").strip()
            key = (ba["code"], cy_a)
            if key in seen:
                aov, aos = seen[key]
            else:
                so_a = cy_map.get(cy_a)
                async with self.eval_lock:
                    eo_a = await asyncio.to_thread(evaluate_solver, self.task_name, ba["code"], "" if so_a else cy_a, "ood", self.ood_repeats, self.cpu_core, 45.0, self.cache_dir, so_a)
                aov, aos = bool(eo_a.valid), float(eo_a.speedup) if (eo_a.valid and math.isfinite(eo_a.speedup)) else 1.0
                seen[key] = (aov, aos)
            per_agent.append({
                "agent_idx": a, "model": ba.get("model_short_id") or cond.roster[a], "dev_valid": True,
                "dev_score": float(ba["dev_speedup"]), "round_idx": int(ba["round_idx"]),
                "ood_valid": aov, "ood_score": aos,
            })
        return {
            "benchmark": "algotune", "task_name": self.task_name, "category": self.spec.category,
            "timing_protocol": _TIMING_PROTOCOL,
            "timing_repeats": {"dev": self.dev_repeats, "test": self.test_repeats, "ood": self.ood_repeats},
            "condition_id": cond.condition_id, "k_families": cond.k_families, "swarm_size": cond.swarm_size,
            "mode": cond.mode, "roster": list(cond.roster), "rounds": cond.rounds,
            "total_calls": len(steps), "total_usd": sum(s["estimated_usd"] for s in steps), "wall_time_s": wall_s,
            "best_dev_valid": bool(best and best.get("dev_valid")), "best_dev_speedup": best["dev_speedup"] if best else 1.0,
            "best_valid_test": tv, "test_speedup": ts, "best_valid_ood": ov, "ood_speedup": os_,
            "best_agent_idx": best["agent_idx"] if best else -1, "best_round_idx": best["round_idx"] if best else -1,
            "best_model": best["model_short_id"] if best else "", "per_agent_ood": per_agent,
            "emergent": emergent, "steps": steps,
        }
