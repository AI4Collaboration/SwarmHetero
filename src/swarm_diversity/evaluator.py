"""Subprocess-isolated, CPU-pinned AlgoTune evaluator with dev, sealed test, and OOD-scale splits."""

from __future__ import annotations

import copy
import cProfile
import hashlib
import importlib.util
import inspect
import io
import json
import math
import os
import pickle
import pstats
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from swarm_diversity.config import ALGOTUNE_TASKS_DIR, RESULTS_DIR, TASKS_BY_NAME, TaskSpec


def _install_algotune_shim() -> None:
    """Register minimal AlgoTuneTasks.base & algotune_tasks.base shims so all 55 vendored tasks import unmodified."""
    if "AlgoTuneTasks.base" in sys.modules:
        return
    pkg = types.ModuleType("AlgoTuneTasks")
    pkg.__path__ = [str(ALGOTUNE_TASKS_DIR)]
    sys.modules["AlgoTuneTasks"] = pkg
    sys.modules["algotune_tasks"] = pkg

    base_path = ALGOTUNE_TASKS_DIR / "base.py"
    spec = importlib.util.spec_from_file_location("AlgoTuneTasks.base", base_path)
    assert spec and spec.loader
    base_mod = importlib.util.module_from_spec(spec)
    sys.modules["AlgoTuneTasks.base"] = base_mod
    sys.modules["algotune_tasks.base"] = base_mod
    spec.loader.exec_module(base_mod)


def load_algotune_task(task_name: str) -> tuple[Any, str, str]:
    """Load an official vendored AlgoTune task instance, description text, and source code."""
    _install_algotune_shim()
    base_mod = sys.modules["AlgoTuneTasks.base"]
    task_dir = ALGOTUNE_TASKS_DIR / task_name
    py_file = task_dir / f"{task_name}.py"
    desc_file = task_dir / "description.txt"
    if not py_file.exists():
        raise FileNotFoundError(f"AlgoTune task file not found: {py_file}")

    mod_name = f"AlgoTuneTasks.{task_name}.{task_name}"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
    else:
        spec = importlib.util.spec_from_file_location(mod_name, py_file)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)

    cls = base_mod.TASK_REGISTRY.get(task_name)
    if cls is None:
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, base_mod.Task) and obj is not base_mod.Task:
                cls = obj
                break
    if cls is None:
        raise RuntimeError(f"No Task subclass found in {py_file}")

    desc = desc_file.read_text(encoding="utf-8") if desc_file.exists() else ""
    src = py_file.read_text(encoding="utf-8")
    return cls(), desc, src


def _extract_reference_context(src: str) -> str:
    """Return task source minus generate_problem (mirrors AlgoTune §B: hide generator)."""
    lines = src.splitlines()
    out: list[str] = []
    skipping = False
    skip_indent = 0
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if not skipping and stripped.startswith("def generate_problem("):
            skipping = True
            skip_indent = indent
            out.append(" " * indent + "# [generate_problem hidden during evaluation]")
            continue
        if skipping:
            if stripped and indent <= skip_indent and (
                stripped.startswith("def ") or stripped.startswith("@") or stripped.startswith("class ")
            ):
                skipping = False
            else:
                continue
        if not skipping:
            out.append(line)
    return "\n".join(out)


@dataclass
class EvalResult:
    valid: bool
    speedup: float  # >= 1.0 if valid & faster, else raw ratio or 0.0 when invalid
    mercy_speedup: float  # AlgoTune convention: max(1.0, speedup) if valid else 1.0
    pass_count: int
    total_count: int
    mean_cand_ms: float
    mean_ref_ms: float
    compile_ok: bool = True
    error_type: str = ""
    error_msg: str = ""
    per_instance_speedups: list[float] = field(default_factory=list)
    profile_report: str = ""
    scaling_report: str = ""
    stress_report: str = ""
    eval_wall_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _pin_single_core(core_id: int = 0) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    try:
        avail = sorted(os.sched_getaffinity(0))
        if avail:
            os.sched_setaffinity(0, {avail[core_id % len(avail)]})
    except Exception:
        pass


def _time_callable(fn, arg, repeats: int = 3, do_warmup: bool = True) -> tuple[Any, float]:
    """Run untimed warmup + `repeats` timed runs keeping min time (AlgoTune §2.3)."""
    if do_warmup:
        _ = fn(copy.deepcopy(arg))
    best_ns = float("inf")
    last_out = None
    for _ in range(repeats):
        inp = copy.deepcopy(arg)
        t0 = time.perf_counter_ns()
        last_out = fn(inp)
        dt = time.perf_counter_ns() - t0
        if dt < best_ns:
            best_ns = dt
    return last_out, best_ns / 1e6  # ms


def build_or_load_dataset_cache(
    task_spec: TaskSpec,
    cache_dir: Path | None = None,
    core_id: int = 0,
    ref_repeats: int = 4,
) -> Path:
    """Create deterministic frozen dev / sealed test / sealed OOD-scale bundles with reference timings."""
    cdir = cache_dir or (RESULTS_DIR / "cache")
    cdir.mkdir(parents=True, exist_ok=True)
    cache_path = cdir / f"{task_spec.name}_n{task_spec.n_base}_ood{task_spec.n_ood}.pkl"
    if cache_path.exists():
        return cache_path

    # Generate and time reference inside a pinned subprocess for clean baseline timings.
    script = f"""
import os, sys, time, copy, pickle
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from swarm_diversity.evaluator import _pin_single_core, load_algotune_task, _time_callable
from swarm_diversity.config import TASKS_BY_NAME

_pin_single_core({core_id})
spec = TASKS_BY_NAME[{task_spec.name!r}]
task, desc, src = load_algotune_task(spec.name)

def make_split(n_val, count, seed_start, repeats):
    problems = []
    ref_ms = []
    for i in range(count):
        seed = seed_start + i
        p = task.generate_problem(n_val, random_seed=seed)
        sol, ms = _time_callable(task.solve, p, repeats=repeats, do_warmup=(i == 0))
        if not task.is_solution(copy.deepcopy(p), sol):
            raise RuntimeError(f"Reference failed is_solution on {{spec.name}} n={{n_val}} seed={{seed}}")
        problems.append((seed, p))
        ref_ms.append(ms)
    return {{"n": n_val, "problems": problems, "ref_ms": ref_ms}}

# Extra small/mid probe instances solely for H3 scaling diagnostic tool (disjoint from test & ood!)
n_small = max(3, spec.n_base // 2)
n_mid = max(spec.n_base + 2, int(round(spec.n_base * 1.35)))
probe_small = task.generate_problem(n_small, random_seed=1900)
_, probe_small_ms = _time_callable(task.solve, probe_small, repeats=2, do_warmup=True)
probe_mid = task.generate_problem(n_mid, random_seed=1901)
_, probe_mid_ms = _time_callable(task.solve, probe_mid, repeats=2, do_warmup=True)

bundle = {{
    "task_name": spec.name,
    "category": spec.category,
    "n_base": spec.n_base,
    "n_ood": spec.n_ood,
    "description": desc,
    "reference_source_visible": None,
    "dev": make_split(spec.n_base, spec.n_dev, spec.dev_seed_start, {ref_repeats}),
    "test": make_split(spec.n_base, spec.n_test, spec.test_seed_start, {ref_repeats}),
    "ood": make_split(spec.n_ood, spec.n_ood_eval, spec.ood_seed_start, max(2, {ref_repeats} - 1)),
    "scaling_probe": {{
        "n_small": n_small,
        "problem_small": probe_small,
        "ref_small_ms": probe_small_ms,
        "n_mid": n_mid,
        "problem_mid": probe_mid,
        "ref_mid_ms": probe_mid_ms,
    }},
}}
with open({str(cache_path)!r} + ".tmp", "wb") as f:
    pickle.dump(bundle, f)
os.replace({str(cache_path)!r} + ".tmp", {str(cache_path)!r})
"""
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed building dataset cache for {task_spec.name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return cache_path


def get_task_prompt_context(task_name: str) -> dict[str, str]:
    """Return task description and reference code (with generate_problem stripped)."""
    _, desc, src = load_algotune_task(task_name)
    return {
        "task_name": task_name,
        "category": TASKS_BY_NAME[task_name].category,
        "description": desc.strip(),
        "reference_code": _extract_reference_context(src),
    }


_WORKER_SCRIPT = r'''
import copy, cProfile, io, json, math, os, pickle, pstats, subprocess, sys, time, traceback
from pathlib import Path

payload_path = Path(sys.argv[1])
result_path = Path(sys.argv[2])
payload = json.loads(payload_path.read_text(encoding="utf-8"))

sys.path.insert(0, payload["src_dir"])
from swarm_diversity.evaluator import _pin_single_core, load_algotune_task

_pin_single_core(payload.get("core_id", 0))

workdir = Path(payload["workdir"])
sys.path.insert(0, str(workdir))
os.chdir(workdir)

def write_res(d):
    result_path.write_text(json.dumps(d), encoding="utf-8")

t_wall0 = time.perf_counter()

# Step 1: Optional Cython compilation (excluded from solve timing, AlgoTune §2.3)
cython_code = payload.get("cython_code") or ""
if cython_code.strip():
    import re as _re
    raw_low = cython_code.lower()
    use_cpp = any(tok in raw_low for tok in (
        "// cpp", "language = c++", "language=c++", "libcpp", "cython.operator",
        'cdef extern from "<', "cdef extern from '<", "std::",
    ))
    # Strip invalid C-style `// cpp` marker lines so Cython never syntax-errors on them
    clean_cy = _re.sub(r"(?m)^\s*//\s*cpp\b.*$", "# distutils: language = c++", cython_code)
    pyx_path = workdir / "_fast_ext.pyx"
    pyx_path.write_text(clean_cy, encoding="utf-8")
    compile_args = ["-O3", "-march=native", "-ffast-math"] + (["-std=c++17"] if use_cpp else [])
    setup_code = f"""
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_fast_ext",
    ["_fast_ext.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args={compile_args!r},
    language={"'c++'" if use_cpp else "'c'"},
)
setup(ext_modules=cythonize([ext], compiler_directives={{"language_level": "3"}}))
"""
    (workdir / "setup.py").write_text(setup_code, encoding="utf-8")
    cproc = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if cproc.returncode != 0:
        err = (cproc.stderr or cproc.stdout)[-1200:]
        write_res({
            "valid": False, "speedup": 0.0, "mercy_speedup": 1.0,
            "pass_count": 0, "total_count": 0, "mean_cand_ms": 0.0, "mean_ref_ms": 0.0,
            "compile_ok": False, "error_type": "cython_compile_error", "error_msg": err,
            "per_instance_speedups": [], "profile_report": "", "scaling_report": "", "stress_report": "",
            "eval_wall_s": time.perf_counter() - t_wall0,
        })
        sys.exit(0)

# Step 2: Write and import solver.py
solver_path = workdir / "solver.py"
solver_path.write_text(payload["solver_code"], encoding="utf-8")

try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("candidate_solver", solver_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["candidate_solver"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Solver"):
        raise AttributeError("solver.py must define class `Solver` with method `solve(self, problem)`")
    solver = mod.Solver()
except Exception as e:
    write_res({
        "valid": False, "speedup": 0.0, "mercy_speedup": 1.0,
        "pass_count": 0, "total_count": 0, "mean_cand_ms": 0.0, "mean_ref_ms": 0.0,
        "compile_ok": False, "error_type": "import_or_init_error",
        "error_msg": traceback.format_exc()[-1400:],
        "per_instance_speedups": [], "profile_report": "", "scaling_report": "", "stress_report": "",
        "eval_wall_s": time.perf_counter() - t_wall0,
    })
    sys.exit(0)

# Step 3: Load official task module BEFORE unpickling bundle (needed for custom task dataclasses/NamedTuples)
task, _, _ = load_algotune_task(payload["task_name"])
with open(payload["cache_path"], "rb") as f:
    bundle = pickle.load(f)

split_name = payload["split"]
split = bundle[split_name]
problems = split["problems"]
ref_ms_list = split["ref_ms"]
repeats = int(payload.get("repeats", 3))

# Untimed warmup on first problem (triggers Numba JIT / lazy init, excluded from timing)
try:
    _warm_out = solver.solve(copy.deepcopy(problems[0][1]))
except Exception as e:
    write_res({
        "valid": False, "speedup": 0.0, "mercy_speedup": 1.0,
        "pass_count": 0, "total_count": len(problems), "mean_cand_ms": 0.0,
        "mean_ref_ms": float(sum(ref_ms_list) / max(1, len(ref_ms_list))),
        "compile_ok": True, "error_type": "runtime_error",
        "error_msg": traceback.format_exc()[-1400:],
        "per_instance_speedups": [], "profile_report": "", "scaling_report": "", "stress_report": "",
        "eval_wall_s": time.perf_counter() - t_wall0,
    })
    sys.exit(0)

pass_count = 0
cand_ms_list = []
per_inst_speedups = []
first_err_type = ""
first_err_msg = ""
stress_notes = []

for idx, ((seed, prob), ref_ms) in enumerate(zip(problems, ref_ms_list)):
    try:
        # First verify correctness on a clean copy
        out = solver.solve(copy.deepcopy(prob))
        ok = bool(task.is_solution(copy.deepcopy(prob), out))
        if not ok:
            if not first_err_type:
                first_err_type = "verification_failed"
                first_err_msg = f"Failed task.is_solution on {split_name} instance #{idx} (seed={seed}). Output type={type(out).__name__}"
            stress_notes.append(f"instance {idx} (seed={seed}): FAILED verifier (type={type(out).__name__})")
            continue
        pass_count += 1

        # Timed measurement: min of `repeats` runs (exact AlgoTune §2.3 protocol)
        best_ns = float("inf")
        for _ in range(repeats):
            p_copy = copy.deepcopy(prob)
            t0 = time.perf_counter_ns()
            _ = solver.solve(p_copy)
            dt = time.perf_counter_ns() - t0
            if dt < best_ns:
                best_ns = dt
            # Early abort slow candidates (>10x reference and >1.5s per single run)
            if (dt / 1e6) > max(1500.0, 12.0 * ref_ms):
                break
        cand_ms = max(best_ns / 1e6, 1e-4)
        cand_ms_list.append(cand_ms)
        sp = ref_ms / cand_ms
        per_inst_speedups.append(sp)
        stress_notes.append(f"instance {idx}: PASS ({cand_ms:.2f}ms vs ref {ref_ms:.2f}ms -> {sp:.2f}x)")
    except Exception as e:
        if not first_err_type:
            first_err_type = "runtime_error"
            first_err_msg = f"Exception on {split_name} instance #{idx} (seed={seed}):\n{traceback.format_exc()[-1000:]}"
        stress_notes.append(f"instance {idx}: EXCEPTION {type(e).__name__}: {str(e)[:120]}")

all_valid = (pass_count == len(problems)) and (len(cand_ms_list) == len(problems))

# Optional multi-size dev boundary gate (uses disjoint dev scaling_probe sizes n_small, n_mid; NEVER touches test/ood)
if split_name == "dev" and all_valid and payload.get("boundary_gate", False):
    sp_info = bundle["scaling_probe"]
    for b_label, b_n, b_prob in [
        ("n_small", sp_info["n_small"], sp_info["problem_small"]),
        ("n_mid", sp_info["n_mid"], sp_info["problem_mid"]),
    ]:
        try:
            b_out = solver.solve(copy.deepcopy(b_prob))
            b_ok = bool(task.is_solution(copy.deepcopy(b_prob), b_out))
            if not b_ok:
                all_valid = False
                first_err_type = "boundary_gate_failed"
                first_err_msg = f"Passed n_base dev instances but FAILED multi-size boundary gate at {b_label}={b_n}."
                break
        except Exception as e:
            all_valid = False
            first_err_type = "boundary_gate_error"
            first_err_msg = f"Passed n_base dev instances but CRASHED on boundary gate {b_label}={b_n}: {type(e).__name__}: {str(e)[:400]}"
            break
mean_ref_ms = float(sum(ref_ms_list) / max(1, len(ref_ms_list)))
mean_cand_ms = float(sum(cand_ms_list) / max(1, len(cand_ms_list))) if cand_ms_list else 0.0

if all_valid and mean_cand_ms > 0:
    # Ratio of total reference time to total candidate time across split instances
    speedup = float(sum(ref_ms_list) / sum(cand_ms_list))
    mercy_speedup = max(1.0, speedup)
else:
    speedup = 0.0
    mercy_speedup = 1.0

# Optional H3 diagnostic tools (ONLY on dev split, never leaking test/ood!)
profile_report = ""
scaling_report = ""
stress_report = ""

if split_name == "dev" and all_valid:
    if payload.get("enable_profile", False):
        try:
            pr = cProfile.Profile()
            p0 = copy.deepcopy(problems[0][1])
            pr.enable()
            solver.solve(p0)
            pr.disable()
            sio = io.StringIO()
            ps = pstats.Stats(pr, stream=sio).sort_stats("tottime")
            ps.print_stats(12)
            profile_report = sio.getvalue()[-1400:]
        except Exception as e:
            profile_report = f"Profiler error: {e}"

    if payload.get("enable_scaling", False):
        try:
            sp_info = bundle["scaling_probe"]
            n_s, p_s, ref_s = sp_info["n_small"], sp_info["problem_small"], sp_info["ref_small_ms"]
            n_m, p_m, ref_m = sp_info["n_mid"], sp_info["problem_mid"], sp_info["ref_mid_ms"]
            t0 = time.perf_counter_ns()
            o_s = solver.solve(copy.deepcopy(p_s))
            ms_s = max((time.perf_counter_ns() - t0) / 1e6, 1e-4)
            ok_s = bool(task.is_solution(copy.deepcopy(p_s), o_s))

            t0 = time.perf_counter_ns()
            o_m = solver.solve(copy.deepcopy(p_m))
            ms_m = max((time.perf_counter_ns() - t0) / 1e6, 1e-4)
            ok_m = bool(task.is_solution(copy.deepcopy(p_m), o_m))

            exp_cand = math.log(max(ms_m, 1e-4) / max(ms_s, 1e-4)) / max(math.log(n_m / n_s), 1e-6)
            exp_ref = math.log(max(ref_m, 1e-4) / max(ref_s, 1e-4)) / max(math.log(n_m / n_s), 1e-6)
            scaling_report = (
                f"Scaling Probe (disjoint dev sizes):\n"
                f"  n={n_s}: cand={ms_s:.2f}ms (ok={ok_s}) vs ref={ref_s:.2f}ms ({ref_s/ms_s:.2f}x)\n"
                f"  n={bundle['n_base']}: cand={mean_cand_ms:.2f}ms vs ref={mean_ref_ms:.2f}ms ({speedup:.2f}x)\n"
                f"  n={n_m}: cand={ms_m:.2f}ms (ok={ok_m}) vs ref={ref_m:.2f}ms ({ref_m/ms_m:.2f}x)\n"
                f"  Estimated empirical exponent T(n)~n^p: cand p={exp_cand:.2f} vs ref p={exp_ref:.2f}"
            )
        except Exception as e:
            scaling_report = f"Scaling probe error: {e}"

if split_name == "dev" and payload.get("enable_stress", False):
    min_sp = min(per_inst_speedups) if per_inst_speedups else 0.0
    max_sp = max(per_inst_speedups) if per_inst_speedups else 0.0
    stress_report = (
        f"Instance Diagnostics ({pass_count}/{len(problems)} passed, speedup range {min_sp:.2f}x..{max_sp:.2f}x):\n"
        + "\n".join("  " + x for x in stress_notes)
    )

write_res({
    "valid": all_valid,
    "speedup": speedup,
    "mercy_speedup": mercy_speedup,
    "pass_count": pass_count,
    "total_count": len(problems),
    "mean_cand_ms": mean_cand_ms,
    "mean_ref_ms": mean_ref_ms,
    "compile_ok": True,
    "error_type": first_err_type,
    "error_msg": first_err_msg,
    "per_instance_speedups": per_inst_speedups,
    "profile_report": profile_report,
    "scaling_report": scaling_report,
    "stress_report": stress_report,
    "eval_wall_s": time.perf_counter() - t_wall0,
})
'''


CYTHON_SO_CACHE_DIR = Path("/tmp/bmk_cache/cython_so_cache")


def precompile_cython(cython_code: str, timeout_s: float = 45.0) -> tuple[bool, Path | None, str]:
    """Compile Cython/C++17 extension outside the single-core timing lock with content-addressed .so caching."""
    if not cython_code or not cython_code.strip():
        return True, None, ""
    raw_low = cython_code.lower()
    use_cpp = any(tok in raw_low for tok in (
        "// cpp", "language = c++", "language=c++", "libcpp", "cython.operator",
        'cdef extern from "<', "cdef extern from '<", "std::",
    ))
    clean_cy = re.sub(r"(?m)^\s*//\s*cpp\b.*$", "# distutils: language = c++", cython_code)
    digest = hashlib.sha256((("cpp:" if use_cpp else "c:") + clean_cy).encode("utf-8")).hexdigest()[:24]
    CYTHON_SO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_so = CYTHON_SO_CACHE_DIR / f"_fast_ext_{digest}.so"
    if cached_so.exists() and cached_so.stat().st_size > 1024:
        return True, cached_so, ""

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"cy_build_{digest[:8]}_"))
    try:
        (tmp_dir / "_fast_ext.pyx").write_text(clean_cy, encoding="utf-8")
        compile_args = ["-O3", "-march=native", "-ffast-math"] + (["-std=c++17"] if use_cpp else [])
        setup_code = f"""
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np

ext = Extension(
    "_fast_ext",
    ["_fast_ext.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args={compile_args!r},
    language={"'c++'" if use_cpp else "'c'"},
)
setup(ext_modules=cythonize([ext], compiler_directives={{"language_level": "3"}}))
"""
        (tmp_dir / "setup.py").write_text(setup_code, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "setup.py", "build_ext", "--inplace"],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            return False, None, (proc.stderr or proc.stdout)[-1200:]
        sos = list(tmp_dir.glob("_fast_ext*.so"))
        if not sos:
            return False, None, "Cython build produced no _fast_ext*.so artifact"
        tmp_dest = CYTHON_SO_CACHE_DIR / f"_fast_ext_{digest}.{os.getpid()}.tmp.so"
        shutil.copy2(sos[0], tmp_dest)
        os.replace(tmp_dest, cached_so)
        return True, cached_so, ""
    except subprocess.TimeoutExpired:
        return False, None, f"Cython compilation timed out (>{timeout_s:.0f}s)"
    except Exception as exc:
        return False, None, f"Cython compile exception: {type(exc).__name__}: {exc}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def evaluate_solver(
    task_name: str,
    solver_code: str,
    cython_code: str = "",
    split: str = "dev",
    repeats: int = 3,
    core_id: int = 0,
    timeout_s: float = 45.0,
    enable_profile: bool = False,
    enable_scaling: bool = False,
    enable_stress: bool = False,
    boundary_gate: bool = False,
    cache_dir: Path | None = None,
    precompiled_so: Path | None = None,
) -> EvalResult:
    """Evaluate candidate solver in a fresh, CPU-pinned subprocess."""
    task_spec = TASKS_BY_NAME[task_name]
    cache_path = build_or_load_dataset_cache(task_spec, cache_dir=cache_dir, core_id=core_id)

    tmp_root = Path(tempfile.mkdtemp(prefix=f"at_eval_{task_name}_"))
    try:
        payload_path = tmp_root / "payload.json"
        result_path = tmp_root / "result.json"
        worker_path = tmp_root / "worker.py"
        workdir = tmp_root / "work"
        workdir.mkdir()

        # Fast-path: reuse cached/precompiled Cython .so directly without invoking GCC inside timing lock!
        effective_cython = cython_code
        if precompiled_so is not None and precompiled_so.exists():
            shutil.copy2(precompiled_so, workdir / "_fast_ext.so")
            effective_cython = ""

        worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")
        payload = {
            "src_dir": str(Path(__file__).resolve().parents[1]),
            "task_name": task_name,
            "workdir": str(workdir),
            "cache_path": str(cache_path),
            "split": split,
            "repeats": repeats,
            "core_id": core_id,
            "solver_code": solver_code,
            "cython_code": effective_cython,
            "enable_profile": enable_profile,
            "enable_scaling": enable_scaling,
            "enable_stress": enable_stress,
            "boundary_gate": boundary_gate,
        }
        payload_path.write_text(json.dumps(payload), encoding="utf-8")

        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
        })
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(worker_path), str(payload_path), str(result_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return EvalResult(
                valid=False,
                speedup=0.0,
                mercy_speedup=1.0,
                pass_count=0,
                total_count=task_spec.n_dev if split == "dev" else task_spec.n_test,
                mean_cand_ms=0.0,
                mean_ref_ms=0.0,
                compile_ok=True,
                error_type="timeout",
                error_msg=f"Evaluation subprocess timed out after {timeout_s:.1f}s",
                eval_wall_s=time.perf_counter() - t0,
            )

        if result_path.exists():
            data = json.loads(result_path.read_text(encoding="utf-8"))
            return EvalResult(**data)

        err = (proc.stderr or proc.stdout or f"Process exited with code {proc.returncode}")[-1200:]
        return EvalResult(
            valid=False,
            speedup=0.0,
            mercy_speedup=1.0,
            pass_count=0,
            total_count=task_spec.n_dev if split == "dev" else task_spec.n_test,
            mean_cand_ms=0.0,
            mean_ref_ms=0.0,
            compile_ok=False,
            error_type="subprocess_crash",
            error_msg=err,
            eval_wall_s=time.perf_counter() - t0,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
