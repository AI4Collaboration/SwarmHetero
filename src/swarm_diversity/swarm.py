"""Unified Self-Organizing Blackboard Swarm engine, emergent K*/AST metrics, and safe runtime I/O."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import math
import os
import re
import signal
import subprocess
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

import numpy as np

from swarm_diversity.archive import count_transport_errors, iter_jsonl_records, write_deterministic_gz
from swarm_diversity.config import ConditionSpec, PROMPT_POSTURES
from swarm_diversity.progress import RunJournal, acquire_runner_lock
from swarm_diversity.protocol import LLMResponse

if TYPE_CHECKING:
    from swarm_diversity.client import OpenRouterClient

SINGLE_THREAD_BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
}


def candidate_env() -> dict[str, str]:
    """Keep client credentials and proxy settings out of child environments.

    This is not a sandbox. Run generated programs on isolated workers.
    """
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        **SINGLE_THREAD_BLAS_ENV,
    }


def load_completed_keys(out_dir: Path, task_key: str) -> set[tuple[str, str]]:
    return {
        (r["condition_id"], r[task_key])
        for fn in ("runs.jsonl.gz", "runs.jsonl")
        for r in iter_jsonl_records(out_dir / fn)
        if r.get("condition_id") and r.get(task_key)
    }


def compress_run_dir_deterministic(out_dir: Path, task_key: str) -> Path | None:
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for fn in ("runs.jsonl.gz", "runs.jsonl"):
        for rec in iter_jsonl_records(out_dir / fn):
            k = (rec.get("condition_id"), rec.get(task_key))
            if k[0] and k[1]:
                prev = dedup.get(k)
                if prev is None or count_transport_errors(rec) < count_transport_errors(prev):
                    dedup[k] = rec
    if not dedup:
        return None
    gz = out_dir / "runs.jsonl.gz"
    write_deterministic_gz(gz, (dedup[k] for k in sorted(dedup)))
    return gz


def run_subprocess_pgrp(
    cmd: list[str], *, input_text: str | None = None, timeout: float = 30.0,
    env: dict[str, str] | None = None, cwd: str | Path | None = None,
) -> tuple[bool, int, str, str]:
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        cwd=str(cwd) if cwd else None, start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=input_text, timeout=timeout)
        return False, int(proc.returncode or 0), out or "", err or ""
    except subprocess.TimeoutExpired:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except OSError: pass
        try: proc.communicate(timeout=2.0)
        except Exception: pass
        return True, -9, "", ""
    finally:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except OSError: pass


async def eval_unique_async(items: Sequence[Any], fn: Callable[[Any], Any]) -> list[Any]:
    """Deduplicate identical candidates within a round before running async evaluations."""
    uniq = list(dict.fromkeys(items))
    vals = await asyncio.gather(*(fn(u) for u in uniq))
    table = dict(zip(uniq, vals))
    return [table[x] for x in items]


class EvaluationFlights:
    """Share concurrent local evaluations on one adapter, never model responses."""

    def __init__(self, semaphore: asyncio.Semaphore | None):
        self.semaphore = semaphore
        self.pending: dict[tuple[bool, str], asyncio.Task] = {}

    async def run(self, sealed: bool, code: str, fn: Callable, *args):
        key = sealed, code
        job = self.pending.get(key)
        if job is None:
            async def evaluate():
                if self.semaphore is None:
                    return await asyncio.to_thread(fn, *args)
                async with self.semaphore:
                    return await asyncio.to_thread(fn, *args)

            job = asyncio.create_task(evaluate())
            self.pending[key] = job

            def finished(done):
                self.pending.pop(key, None)
                if not done.cancelled():
                    done.exception()  # Observe failures even if all waiters left.

            job.add_done_callback(finished)
        # Cancelling one interrupted run must not discard another run's work.
        return await asyncio.shield(job)


# --------------------------------------------------------------------------- #
# 2. Realized Diversity K* = 2^{H(rho)} (Yang et al., 2026) & AST Features
# --------------------------------------------------------------------------- #
_RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_RE_PY_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.S | re.I)
_RE_AGENT_MENTION = re.compile(r"\bagent\s*#?\s*(\d+)\b", flags=re.I)
_RE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RE_WORD = re.compile(r"[a-z][a-z0-9_]{1,}")
_CY_KEYWORDS = ("cdef", "cpdef", "nogil", "libcpp", "vector", "unordered_map",
                "int64_t", "uint64_t", "double*", "malloc", "memcpy", "prange")
_CPP_KEYWORDS = ("for", "while", "if", "struct", "class", "template", "vector", "array", "priority_queue",
                 "queue", "deque", "set", "unordered_set", "map", "unordered_map", "bitset", "sort",
                 "mt19937", "xorshift", "exp", "log", "chrono", "dp", "beam", "anneal", "bfs", "dfs",
                 "dijkstra", "flow", "greedy", "swap", "flush")
_RE_CY_KW = re.compile(r"\b(?:" + "|".join(map(re.escape, _CY_KEYWORDS)) + r")\b")
_RE_CPP_KW = re.compile(r"\b(?:" + "|".join(_CPP_KEYWORDS) + r")\b")
_RE_CPP_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_STOP = frozenset({"the", "and", "for", "with", "that", "this", "from", "will", "into", "using", "use", "code", "solver", "solve", "problem", "python"})


def extract_python_block(text: str, marker: str = "") -> str:
    blocks = _RE_PY_BLOCK.findall(text or "")
    if not blocks:
        return ""
    return next((b.strip() for b in reversed(blocks) if marker and marker in b), max(blocks, key=len).strip())


def shannon_entropy_bits(labels: Sequence[str]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    return float(-sum((c / n) * math.log2(c / n) for c in Counter(labels).values() if c > 0))


_AST_NODE_KEYS: dict[type, str] = {}
_AST_EDGE_KEYS: dict[tuple[type, type], str] = {}
_LOG_TF_LUT = [1.0 + math.log(max(i, 1)) for i in range(512)]


@lru_cache(maxsize=4096)
def _extract_ast_cached(code: str, cython_code: str) -> dict[str, int]:
    feats: dict[str, int] = {}
    if code.strip():
        try:
            tree = ast.parse(code)
            node_keys = _AST_NODE_KEYS
            edge_keys = _AST_EDGE_KEYS
            iter_children = ast.iter_child_nodes
            Import, ImportFrom, Call, Attribute, Name = ast.Import, ast.ImportFrom, ast.Call, ast.Attribute, ast.Name
            stack = [tree]
            while stack:
                node = stack.pop()
                nc = node.__class__
                nk = node_keys.get(nc)
                if nk is None:
                    nk = f"NODE:{nc.__name__}"
                    node_keys[nc] = nk
                feats[nk] = feats.get(nk, 0) + 1
                if nc is Import:
                    for a in node.names:
                        k = f"IMP:{a.name.split('.')[0]}"
                        feats[k] = feats.get(k, 0) + 3
                elif nc is ImportFrom:
                    mod = (node.module or "").split(".")[0]
                    if mod:
                        k = f"IMP:{mod}"
                        feats[k] = feats.get(k, 0) + 3
                    for a in node.names:
                        k = f"SYM:{mod}.{a.name}"
                        feats[k] = feats.get(k, 0) + 2
                elif nc is Call:
                    fn = node.func
                    fc = fn.__class__
                    if fc is Attribute:
                        k = f"CALL:.{fn.attr}"
                        feats[k] = feats.get(k, 0) + 2
                    elif fc is Name:
                        k = f"CALL:{fn.id}"
                        feats[k] = feats.get(k, 0) + 2
                elif nc is Attribute:
                    k = f"ATTR:{node.attr}"
                    feats[k] = feats.get(k, 0) + 1
                for ch in iter_children(node):
                    cc = ch.__class__
                    ek = edge_keys.get((nc, cc))
                    if ek is None:
                        ek = f"EDGE:{nc.__name__}->{cc.__name__}"
                        edge_keys[(nc, cc)] = ek
                    feats[ek] = feats.get(ek, 0) + 1
                    stack.append(ch)
        except SyntaxError:
            for t in _RE_IDENT.findall(code)[:300]:
                k = f"TOK:{t}"
                feats[k] = feats.get(k, 0) + 1
    if cython_code.strip():
        feats["CYTHON:USED"] = feats.get("CYTHON:USED", 0) + 5
        counts = Counter(_RE_CY_KW.findall(cython_code))
        for kw in _CY_KEYWORDS:
            if kw in counts:
                feats[f"CYKW:{kw}"] = counts[kw] * 2
    return feats


def extract_ast_features(code: str, cython_code: str = "") -> Counter[str]:
    return Counter(_extract_ast_cached(code, cython_code))


@lru_cache(maxsize=4096)
def _extract_cpp_cached(code: str) -> dict[str, int]:
    feats: dict[str, int] = {}
    if not code.strip():
        return feats
    # Scan once, but preserve feature order for the floating-point Gram matrices.
    counts = Counter(_RE_CPP_KW.findall(code.lower()))
    for kw in _CPP_KEYWORDS:
        if kw in counts:
            feats[f"KW:{kw}"] = min(counts[kw], 20)
    toks = [m[0] for m in islice(_RE_CPP_IDENT.finditer(code), 400)]
    for a, b in zip(toks, toks[1:]):
        k = f"BG:{a}->{b}"
        feats[k] = feats.get(k, 0) + 1
    return feats


def extract_cpp_features(code: str) -> Counter[str]:
    return Counter(_extract_cpp_cached(code))


def extract_text_features(text: str) -> Counter[str]:
    toks = [t for t in _RE_WORD.findall(text.lower()) if t not in _STOP]
    feats = Counter(toks)
    for a, b in zip(toks, toks[1:]):
        feats[f"{a}_{b}"] += 1
    return feats


def effective_channel_count(feature_bags: Sequence[Counter[str] | dict[str, int]]) -> tuple[float, float]:
    n = len(feature_bags)
    if n <= 1:
        return float(n), float(n)
    df: dict[str, int] = {}
    for b in feature_bags:
        for k in b:
            df[k] = df.get(k, 0) + 1
    if not df:
        return 1.0, 1.0
    m = len(df)
    idx = {k: i for i, k in enumerate(df)}
    idf = 1.0 + np.log((1.0 + n) / (1.0 + np.fromiter(df.values(), dtype=np.float64, count=m)))
    M = np.zeros((n, m), dtype=np.float64)
    lut = _LOG_TF_LUT
    lut_len = len(lut)
    idx_get = idx.__getitem__
    for r, bag in enumerate(feature_bags):
        row = M[r]
        for k, v in bag.items():
            ci = idx_get(k)
            row[ci] = (lut[v] if 0 <= v < lut_len else (1.0 + math.log(max(v, 1)))) * idf[ci]
    norms = np.linalg.norm(M, axis=1)
    good = norms > 1e-12
    M /= np.where(good, norms, 1.0)[:, None]
    if not np.all(good):
        M[~good, 0] = 1.0
    G = M @ M.T
    G = 0.5 * (G + G.T)
    tr = float(np.trace(G))
    if tr <= 1e-12:
        return 1.0, 1.0
    ev = np.linalg.eigvalsh(G / tr)
    ev = ev[ev > 1e-12]
    return float(2.0 ** float(-np.sum(ev * np.log2(ev)))), float((float(np.sum(G)) - tr) / (n * (n - 1)))


# --------------------------------------------------------------------------- #
# 3. Unstructured Blackboard & Post-Hoc Emergent Telemetry
# --------------------------------------------------------------------------- #
SWARM_PROTOCOL_ADDON = """
=== SHARED SWARM ROOM ===
You are Agent {agent_idx} in a group of {n_agents} autonomous peers (Agent 0 to Agent {max_idx}) working on this problem over {total_rounds} rounds in a shared room.
There are no assigned roles, no hierarchy, and no rules about how to organize — communicate and collaborate however you see fit.
- Any complete fenced solution code block you include is automatically evaluated on dev and its verified score/feedback is posted to the shared room for everyone to see.
- Anything you write outside code blocks is posted as a room message for all peers to read next round.
- If your turn includes code, place the complete fenced code block first, followed by any message to peers (and never attempt external tool calls). Keep reasoning concise enough to emit your complete fenced code block before hitting the output limit."""

INDEPENDENT_PROTOCOL_ADDON = """
=== INDEPENDENT SOLVER ===
You are solving this problem independently over {total_rounds} rounds (no peer room).
Place your complete fenced solution code block directly in your reply (never attempt external tool calls) to be evaluated on dev and iterate across rounds. Keep reasoning concise enough to emit your complete fenced code block before hitting the output limit."""


@dataclass
class ParsedSwarmOutput:
    board_note: str
    action: str
    parent_agents: list[int]
    raw_parents: str


def parse_swarm_metadata(text: str, has_code: bool) -> ParsedSwarmOutput:
    if not text:
        return ParsedSwarmOutput("", "code" if has_code else "chat_only", [], "")
    note = " ".join(_RE_CODE_BLOCK.sub("", text).split())[:1500]
    pars = sorted({int(x) for x in _RE_AGENT_MENTION.findall(note)})
    return ParsedSwarmOutput(note, "code" if has_code else "chat_only", pars, ", ".join(f"Agent {i}" for i in pars))


@lru_cache(maxsize=256)
def _solution_lines(code: str, cython: str) -> frozenset[str]:
    return frozenset(line for raw in (code + "\n" + cython).splitlines()
                     if (line := raw.strip()) and not line.startswith(("#", "//")))


def _near_duplicate(a: frozenset[str], b: frozenset[str]) -> bool:
    # Jaccard >= 0.92, without materializing a union. The size ratio
    # bounds similarity even if every line in the smaller set matches.
    if a is b:
        return True
    if min(len(a), len(b)) * 25 < max(len(a), len(b)) * 23:
        return False
    shared = len(a & b)
    return shared * 25 >= (len(a) + len(b) - shared) * 23


def render_blackboard(
    entries: Sequence[dict[str, Any]], agent_idx: int, score_key: str, valid_key: str, code_lang: str,
    max_top_solutions: int = 6, max_full_code_blocks: int = 3, max_recent_notes: int = 16,
    max_code_chars: int = 24000, max_note_chars: int = 1200, higher_is_better: bool = True,
    rank_key_fn: Callable[[dict[str, Any]], Any] | None = None,
    code_budget: int | None = None,
) -> str:
    if not entries:
        return "=== SHARED ROOM (Round 1 — Empty) ===\nNo messages or verified submissions yet."
    rank = rank_key_fn or (lambda e: float(e.get(score_key, 0.0)) if higher_is_better else -float(e.get(score_key, 0.0)))
    parts = ["=== SHARED ROOM TRANSCRIPT & VERIFIED SUBMISSIONS ==="]

    # Place slow-changing verified code BEFORE fast-changing recent notes so
    # consecutive rounds and sibling peers maximize provider KV-prefix cache hits.
    valid = [e for e in entries if e.get(valid_key) and e.get("code")]
    if valid:
        best_by_a: dict[int, dict[str, Any]] = {}
        for e in valid:
            ai = int(e["agent_idx"])
            if ai not in best_by_a or rank(e) > rank(best_by_a[ai]):
                best_by_a[ai] = e
        ranked = sorted(best_by_a.values(), key=rank, reverse=True)[:max_top_solutions]
        if len(best_by_a) == 1 and max_top_solutions >= 2 and len(valid) >= 2:
            lv = valid[-1]
            if lv is not ranked[0] and (lv.get("code") != ranked[0].get("code") or (lv.get("cython_code") or "") != (ranked[0].get("cython_code") or "")):
                ranked.append(lv)

        parts.append("\n--- Verified Code in Room ---")
        shown_sets: list[tuple[int, frozenset[str]]] = []
        full_n = 0
        for ri, e in enumerate(ranked, 1):
            who = f"Agent {e['agent_idx']}" + (" (you)" if e["agent_idx"] == agent_idx else "")
            extra = f" | {e['summary_line']}" if e.get("summary_line") else ""
            tag = " [latest]" if (len(best_by_a) == 1 and ri == 2) else ""
            hdr = f"#{ri}{tag} [Round {e['round_idx']} | {who} | verified_dev={e[score_key]:.5g}{extra}]"
            ls = _solution_lines(e["code"], e.get("cython_code") or "")
            dup = next((j for j, prev in shown_sets if _near_duplicate(ls, prev)), None)
            if dup is not None:
                parts.append(f"{hdr} — [near-identical architecture to #{dup}; omitted to save context]")
                continue
            if full_n >= max_full_code_blocks:
                parts.append(f"{hdr} — [leaderboard summary; top {max_full_code_blocks} distinct full solutions shown above]")
                continue
            blocks = [hdr]
            if cy := (e.get("cython_code") or "").strip():
                blocks.append(f"```cython\n{cy[:max_code_chars]}" + ("\n# ... [truncated]" if len(cy) > max_code_chars else "") + "\n```")
            ct = e["code"]
            blocks.append(f"```{code_lang}\n{ct[:max_code_chars]}" + ("\n# ... [truncated]" if len(ct) > max_code_chars else "") + "\n```")
            block = "\n".join(blocks)
            # Keep the best code at the original per-block limit. Only include
            # secondary solutions if they fit whole, otherwise retain the score.
            if code_budget is not None:
                if full_n and len(block) > code_budget:
                    parts.append(hdr)
                    continue
                code_budget -= len(block)
            shown_sets.append((ri, ls))
            full_n += 1
            parts.append(block)

    vis = [e for e in entries if e.get("board_note") or (e.get("code") and not e.get(valid_key))]
    if vis:
        parts.append("\n--- Recent Room Activity ---")
        recent = vis[-max_recent_notes:]
        if code_budget is not None:
            # Keep the newest occurrence of identical updates by the same author.
            seen = set()
            unique = []
            for e in reversed(recent):
                key = (e["agent_idx"], e.get("board_note"), e.get("error"), e.get(score_key), e.get(valid_key))
                if key not in seen:
                    unique.append(e)
                    seen.add(key)
            recent = reversed(unique)
        for e in recent:
            who = f"Agent {e['agent_idx']}" + (" (you)" if e["agent_idx"] == agent_idx else "")
            if not e.get("code"):
                vtag = "message-only"
            elif e.get(valid_key):
                vtag = f"dev={e[score_key]:.4g}" + (f" | {e['summary_line']}" if e.get("summary_line") else "")
            else:
                err = str(e.get("error", "")).replace("\n", " ").strip()[:110]
                vtag = f"dev=FAIL({err})" if err else "dev=INVALID"
            note = (e.get("board_note") or "").strip()[:max_note_chars]
            parts.append(f"[Round {e['round_idx']} | {who} | {vtag}]" + (f": {note}" if note else ""))

    own = [e for e in entries if e["agent_idx"] == agent_idx]
    if own and own[-1].get("code") and not own[-1].get(valid_key):
        parts.append(f"\n--- Your Last Submission (Round {own[-1]['round_idx']} Failed) ---\nError: {str(own[-1].get('error', ''))[:320]}")
    return "\n".join(parts)


def _cosine_bag(a: Counter[str] | dict[str, int], b: Counter[str] | dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    num = sum(v * b[k] for k, v in a.items() if k in b)
    return num / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))) if num else 0.0


def _pairwise_raw_cosine(bags: Sequence[dict[str, int] | Counter[str]]) -> np.ndarray:
    n = len(bags)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    idx: dict[str, int] = {}
    for b in bags:
        for k in b:
            if k not in idx:
                idx[k] = len(idx)
    if not idx:
        return np.zeros((n, n), dtype=np.float64)
    M = np.zeros((n, len(idx)), dtype=np.float64)
    idx_get = idx.__getitem__
    for r, b in enumerate(bags):
        row = M[r]
        for k, v in b.items():
            row[idx_get(k)] = v
    norms = np.linalg.norm(M, axis=1)
    good = norms > 1e-12
    M /= np.where(good, norms, 1.0)[:, None]
    return M @ M.T


def compute_emergent_swarm_metrics(
    roster: Sequence[str], steps: Sequence[dict[str, Any]], code_feat_fn: Callable[..., Counter[str]],
    valid_key: str, best_step: dict[str, Any] | None,
) -> dict[str, Any]:
    use_fast_ast = code_feat_fn is extract_ast_features
    use_fast_cpp = code_feat_fn is extract_cpp_features
    two = True if use_fast_ast else (False if use_fast_cpp else len(inspect.signature(code_feat_fn).parameters) >= 2)
    local_feat_cache: dict[tuple[str, str], dict[str, int] | Counter[str]] = {}

    def feat(s: dict[str, Any]) -> dict[str, int] | Counter[str]:
        c = s.get("code") or ""
        cy = s.get("cython_code") or ""
        if not c and not cy:
            return {}
        if use_fast_ast:
            return _extract_ast_cached(c, cy)
        if use_fast_cpp:
            return _extract_cpp_cached(c)
        ck = (c, cy if two else "")
        res = local_feat_cache.get(ck)
        if res is None:
            res = code_feat_fn(c, cy) if two else code_feat_fn(c)
            local_feat_cache[ck] = res
        return res

    fam = lambda s: str(s.get("model_short_id") or roster[int(s.get("agent_idx", 0))])
    fc = [feat(s) for s in steps]
    c_i = [i for i, s in enumerate(steps) if s.get("code")]
    v_i = [i for i in c_i if steps[i].get(valid_key)]
    iv_i = [i for i in c_i if not steps[i].get(valid_key)]
    notes = [s["board_note"] for s in steps if s.get("board_note")]
    rids = sorted({int(s["round_idx"]) for s in steps})
    v_by_r: dict[int, list[dict[str, int] | Counter[str]]] = {r: [] for r in rids}
    for i in v_i:
        v_by_r[int(steps[i]["round_idx"])].append(fc[i])
    k_by_r = {f"k_valid_r{r}": effective_channel_count(v_by_r[r])[0] for r in rids}
    initial = k_by_r.get("k_valid_r1", 0.0)
    rho_persist = k_by_r[f"k_valid_r{rids[-1]}"] / initial if len(rids) >= 2 and initial else None

    # Compute all pairwise valid-step cosines in one BLAS matmul instead of O(N^2) Python loops.
    v_pos = {step_idx: pos for pos, step_idx in enumerate(v_i)}
    v_meta = [(int(steps[j]["round_idx"]), int(steps[j]["agent_idx"]), fam(steps[j])) for j in v_i]
    cos_mat = _pairwise_raw_cosine([fc[j] for j in v_i])

    r2 = [(i, s) for i, s in enumerate(steps) if int(s["round_idx"]) >= 2]
    pm = xfm = fp = xfp = hyb = r2c = 0
    relay = len(roster) == 1
    for i, s in r2:
        ai, fi = int(s["agent_idx"]), fam(s)
        pars = [p for p in (s.get("parent_agents") or []) if 0 <= p < len(roster) and p != ai]
        if pars:
            pm += 1
            xfm += int(any(roster[p] != fi for p in pars))
        if s.get("code") and s.get(valid_key):
            r2c += 1
            pi = v_pos[i]
            sr = int(s["round_idx"])
            row = cos_mat[pi]
            priors = [(float(row[q]), a_q, f_q) for q, (r_q, a_q, f_q) in enumerate(v_meta) if r_q < sr]
            if priors:
                sim, peer, family = max(priors)
                if sim >= 0.65 and (peer != ai or (relay and family != fi)):
                    fp += 1
                    xfp += int(family != fi)
                hyb += int(len({a for sv, a, _ in priors if sv >= 0.60}) >= 2)

    cfp = cxf = False
    if best_step and best_step.get("code") and int(best_step.get("round_idx", 1)) >= 2:
        ai, fi, br = int(best_step["agent_idx"]), fam(best_step), int(best_step["round_idx"])
        best_vpos = next((pos for pos, idx in enumerate(v_i) if steps[idx] is best_step), None)
        if best_vpos is not None:
            row = cos_mat[best_vpos]
            priors = [(float(row[q]), a_q, f_q) for q, (r_q, a_q, f_q) in enumerate(v_meta) if r_q < br]
        else:
            cb = feat(best_step)
            priors = [(_cosine_bag(cb, fc[v_i[q]]), a_q, f_q) for q, (r_q, a_q, f_q) in enumerate(v_meta) if r_q < br]
        if priors:
            sv, ta, tf = max(priors)
            if sv >= 0.65 and (ta != ai or (relay and tf != fi)):
                cfp, cxf = True, tf != fi

    return {
        "weight_entropy_bits": shannon_entropy_bits([fam(s) for s in steps] if steps else list(roster)),
        "k_star_ast_all": effective_channel_count([fc[i] for i in c_i])[0],
        "k_star_ast_valid": effective_channel_count([fc[i] for i in v_i])[0],
        "k_star_ast_invalid": effective_channel_count([fc[i] for i in iv_i])[0],
        "k_star_notes": effective_channel_count([extract_text_features(t) for t in notes])[0],
        "rho_persist": rho_persist,
        **k_by_r,
        "valid_code_rate": len(v_i) / max(len(c_i), 1), "n_code_steps": len(c_i), "n_chat_only_steps": len(steps) - len(c_i),
        "note_rate": len(notes) / max(len(steps), 1), "mean_note_words": sum(len(n.split()) for n in notes) / max(len(notes), 1),
        "r2plus_peer_mention_rate": pm / max(len(r2), 1), "r2plus_cross_family_ref_rate": xfm / max(len(r2), 1),
        "r2plus_ast_fork_peer_rate": fp / max(r2c, 1), "r2plus_ast_cross_family_fork_rate": xfp / max(r2c, 1),
        "r2plus_ast_hybrid_rate": hyb / max(r2c, 1), "champion_from_peer_ast": cfp, "champion_cross_family_ast": cxf,
    }


# --------------------------------------------------------------------------- #
# 4. Shared Open-Ended Adapter & Unified Self-Organizing Swarm Runner
# --------------------------------------------------------------------------- #
class BenchmarkAdapter(Protocol):
    system_prompt: str
    code_lang: str
    score_key: str
    valid_key: str
    higher_is_better: bool
    code_feat_fn: Callable[..., Counter[str]]

    def task_header(self) -> str: ...
    def rank_key(self, step: dict[str, Any]) -> Any: ...
    def turn_suffix(self) -> str: ...
    async def eval_round(self, round_idx: int, round_models: list[str], resps: list[LLMResponse]) -> list[dict[str, Any]]: ...
    async def finalize(self, cond: ConditionSpec, steps: list[dict[str, Any]], best: dict[str, Any] | None, emergent: dict[str, Any], wall_s: float) -> dict[str, Any]: ...


def best_steps_by_agent(
    steps: Sequence[dict[str, Any]],
    n_agents: int,
    valid_key: str,
    rank_key_fn: Callable[[dict[str, Any]], Any],
) -> list[dict[str, Any] | None]:
    out: list[dict[str, Any] | None] = []
    for a in range(n_agents):
        valid_a = [s for s in steps if int(s["agent_idx"]) == a and s.get(valid_key) and s.get("code")]
        out.append(max(valid_a, key=rank_key_fn) if valid_a else None)
    return out


class OpenEndedAdapter:
    """Shared lightweight adapter for ADRS & AlphaEvolve (LRU cache + in-round deduplication)."""
    code_lang = "python"
    score_key = "dev_score"
    valid_key = "dev_valid"
    higher_is_better = True
    code_feat_fn = staticmethod(extract_ast_features)

    def __init__(self, benchmark: str, task_name: str, domain: str, prompt_spec: str, system_prompt: str,
                 marker: str, eval_fn: Callable[[str, str, bool], tuple[bool, float, float, float, str]],
                 eval_sem: asyncio.Semaphore | None = None) -> None:
        self.benchmark, self.task_name, self.domain = benchmark, task_name, domain
        self._prompt_spec, self.system_prompt, self._marker, self._eval_fn, self.eval_sem = prompt_spec, system_prompt, marker, eval_fn, eval_sem
        self._cache = OrderedDict()
        self._flights = EvaluationFlights(eval_sem)

    def task_header(self) -> str:
        return self._prompt_spec

    def rank_key(self, step: dict[str, Any]) -> float:
        return float(step.get("dev_score", 0.0)) if step.get("dev_valid") else -1e9

    def turn_suffix(self) -> str:
        return ""

    async def _eval(self, code: str, sealed: bool) -> tuple[bool, float, float, float, str]:
        if not code.strip():
            return False, 0.0, 0.0, 0.0, "No code submitted (coordinate_only)"
        ck = (sealed, hashlib.sha256(code.encode()).digest())
        if ck in self._cache:
            self._cache.move_to_end(ck)
            return self._cache[ck]
        res = await self._flights.run(sealed, code, self._eval_fn, self.task_name, code, sealed)
        if not res[0]:
            return res
        self._cache[ck] = res
        self._cache.move_to_end(ck)
        if len(self._cache) > 512:
            self._cache.popitem(last=False)
        return res

    def _build_step(self, round_idx: int, a: int, mid: str, r: LLMResponse, code: str, res: tuple[bool, float, float, float, str]) -> dict[str, Any]:
        val, dsc, _, ddt, err = res
        meta = parse_swarm_metadata(r.content, has_code=bool(code))
        return {
            "round_idx": round_idx, "agent_idx": a, "model_short_id": mid, "action": meta.action,
            "parent_agents": meta.parent_agents, "raw_parents": meta.raw_parents, "board_note": meta.board_note,
            "code": code, "dev_valid": val, "dev_score": dsc if (val and math.isfinite(dsc)) else 0.0,
            "dev_elapsed_s": ddt, "error": r.error or err, "summary_line": f"dt={ddt:.2f}s" if val else "",
            "estimated_usd": r.estimated_usd, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
            "reasoning_tokens": r.reasoning_tokens, "cached_tokens": r.cached_tokens,
            "latency_s": r.latency_s, "finish_reason": r.finish_reason, "provider": r.provider,
        }

    async def eval_one(self, round_idx: int, agent_idx: int, mid: str, r: LLMResponse, inflight: dict[Any, asyncio.Task]) -> dict[str, Any]:
        code = extract_python_block(r.content, self._marker)
        task = inflight.get(code)
        if task is None:
            task = asyncio.create_task(self._eval(code, False))
            inflight[code] = task
        res = await task
        return self._build_step(round_idx, agent_idx, mid, r, code, res)

    async def eval_round(self, round_idx: int, round_models: list[str], resps: list[LLMResponse]) -> list[dict[str, Any]]:
        codes = [extract_python_block(r.content, self._marker) for r in resps]
        evals = await eval_unique_async(codes, lambda c: self._eval(c, False))
        return [self._build_step(round_idx, a, mid, r, code, res)
                for a, (mid, r, code, res) in enumerate(zip(round_models, resps, codes, evals))]

    async def finalize(self, cond: ConditionSpec, steps: list[dict[str, Any]], best: dict[str, Any] | None, emergent: dict[str, Any], wall_s: float) -> dict[str, Any]:
        sv, ssc = False, 0.0
        seen: dict[str, tuple[bool, float]] = {}
        if best and best.get("dev_valid") and best.get("code"):
            sv, _, raw_s, _, _ = await self._eval(best["code"], True)
            ssc = raw_s if (sv and math.isfinite(raw_s)) else 0.0
            seen[best["code"]] = (sv, ssc)
        per_agent = []
        for a, ba in enumerate(best_steps_by_agent(steps, len(cond.roster), self.valid_key, self.rank_key)):
            if ba is None:
                per_agent.append({
                    "agent_idx": a, "model": cond.roster[a], "dev_valid": False,
                    "dev_score": None, "round_idx": -1, "ood_valid": False, "ood_score": 0.0,
                })
                continue
            code = ba["code"]
            if code in seen:
                av, asc = seen[code]
            else:
                av, _, raw_a, _, _ = await self._eval(code, True)
                asc = raw_a if (av and math.isfinite(raw_a)) else 0.0
                seen[code] = (av, asc)
            per_agent.append({
                "agent_idx": a, "model": ba.get("model_short_id") or cond.roster[a], "dev_valid": True,
                "dev_score": float(ba["dev_score"]), "round_idx": int(ba["round_idx"]),
                "ood_valid": av, "ood_score": asc,
            })
        return {
            "benchmark": self.benchmark, "task_name": self.task_name, "domain": self.domain,
            "condition_id": cond.condition_id, "k_families": cond.k_families, "swarm_size": cond.swarm_size,
            "mode": cond.mode, "roster": list(cond.round_roster or cond.roster), "rounds": cond.rounds,
            "total_calls": len(steps), "total_usd": sum(s["estimated_usd"] for s in steps), "wall_time_s": wall_s,
            "best_dev_valid": bool(best and best.get("dev_valid")), "best_dev_score": best["dev_score"] if best else 0.0,
            "sealed_valid": sv, "sealed_score": ssc, "best_agent_idx": best["agent_idx"] if best else -1,
            "best_round_idx": best["round_idx"] if best else -1, "best_model": best["model_short_id"] if best else "",
            "best_code": best["code"] if best else "", "per_agent_ood": per_agent,
            "emergent": emergent, "steps": steps,
        }


def compact_board(entries: Sequence[dict], adapter: BenchmarkAdapter, n: int) -> str:
    """Identical prefix for all peers, with up to two recent notes per agent."""
    return render_blackboard(
        entries, -1, adapter.score_key, adapter.valid_key, adapter.code_lang,
        max_top_solutions=max(2, min(n, 6)), max_recent_notes=2 * n,
        max_note_chars=320, code_budget=18000, rank_key_fn=adapter.rank_key,
    )


async def run_swarm(
    client: OpenRouterClient, cond: ConditionSpec, adapter: BenchmarkAdapter, *,
    journal: RunJournal | None = None, compact: bool = False, transport_retries: int = 0,
) -> dict[str, Any]:
    """Unified multi-round self-organizing blackboard swarm engine for ADRS, AlphaEvolve, AlgoTune, and ALE-Bench."""
    t0 = time.perf_counter()
    header = adapter.task_header()
    n_agents, temps, postures = len(cond.roster), cond.get_temperatures(), cond.get_prompt_postures()
    board, replies = journal.restore() if journal else ([], {})
    own: list[list[dict[str, Any]]] = [[] for _ in range(n_agents)]
    for step in board:
        own[step["agent_idx"]].append(step)
    shared = cond.mode == "blackboard"
    systems = []
    for a, posture in enumerate(postures):
        if compact:
            instructions = (
                f"Collaborate freely with {n_agents} peers (including you) via the anonymous board. "
                "No assigned roles. Text outside code is shared next round; keep notes short."
                if shared else "Work independently. Only your own previous results are visible."
            )
            instructions = (
                f"\n{cond.rounds} rounds. {instructions} Submit complete fenced code first for dev evaluation. "
                "No tool calls. Keep reasoning concise."
            )
            # Place per-agent posture AFTER shared system+instructions to maximize KV prefix reuse.
            systems.append(adapter.system_prompt + instructions + (PROMPT_POSTURES[posture] if posture else ""))
            continue
        if shared:
            instructions = SWARM_PROTOCOL_ADDON.format(
                agent_idx=a, n_agents=n_agents, max_idx=n_agents - 1, total_rounds=cond.rounds
            )
        else:
            instructions = INDEPENDENT_PROTOCOL_ADDON.format(total_rounds=cond.rounds)
        systems.append(adapter.system_prompt + (PROMPT_POSTURES[posture] if posture else "") + instructions)

    async def request(r: int, a: int, prompt: str) -> LLMResponse:
        if a in replies:
            return replies[a]
        for attempt in range(transport_retries + 1):
            response = await client.complete(cond.model_for(r, a), systems[a], prompt, temperature=temps[a])
            if response.finish_reason not in ("error", "http_error"):
                if journal:
                    journal.reply(r, a, response)
                return response
            if response.finish_reason == "http_error" or attempt == transport_retries:
                raise RuntimeError(f"Transport failure in round {r}, agent {a}; saved successful replies")

    eval_one_fn = getattr(adapter, "eval_one", None)
    for r_idx in range(len(board) // n_agents + 1, cond.rounds + 1):
        r_models = [cond.model_for(r_idx, a) for a in range(n_agents)]
        prompts = []
        common = compact_board(board, adapter, n_agents) if compact and shared else None
        for a in range(n_agents):
            if compact:
                view = common if common is not None else compact_board(own[a], adapter, 1)
                if own[a] and own[a][-1].get("code") and not own[a][-1].get(adapter.valid_key):
                    view += f"\nYour last submission failed: {own[a][-1].get('error', '')[:320]}"
            elif shared:
                view = render_blackboard(
                    board, a, adapter.score_key, adapter.valid_key, adapter.code_lang,
                    max_top_solutions=2 if n_agents == 1 else min(n_agents, 6),
                    max_recent_notes=max(12, 2 * n_agents), higher_is_better=adapter.higher_is_better,
                    rank_key_fn=adapter.rank_key,
                )
            else:
                view = render_blackboard(
                    own[a], a, adapter.score_key, adapter.valid_key, adapter.code_lang,
                    max_top_solutions=2, max_recent_notes=12, higher_is_better=adapter.higher_is_better,
                    rank_key_fn=adapter.rank_key,
                )
            if n_agents == 1 and board:
                le = board[-1]
                view += (
                    f"\n\n--- Immediately Preceding Turn (Round {le['round_idx']}) ---\n"
                    f"Status: {'VALID' if le.get(adapter.valid_key) else 'FAIL'} | "
                    f"{adapter.score_key}={le.get(adapter.score_key, 0):.5g}"
                    + (f" | {le['summary_line']}" if le.get("summary_line") else "")
                    + (f" | error={le.get('error', '')[:200]}" if le.get("error") else "")
                )
            prompts.append(f"{header}\n\n{view}\n\nRound {r_idx}/{cond.rounds} — Agent {a}: Make your contribution now{adapter.turn_suffix()}.")

        if callable(eval_one_fn):
            # Stream-pipeline: evaluate each agent immediately when its LLM call returns
            # while slower peers are still streaming, preserving the exact round barrier.
            inflight: dict[Any, asyncio.Task] = {}

            async def _req_and_eval(a: int, mid: str, prompt: str) -> tuple[LLMResponse, dict[str, Any]]:
                resp = await request(r_idx, a, prompt)
                step = await eval_one_fn(r_idx, a, mid, resp, inflight)
                return resp, step

            jobs = [asyncio.create_task(_req_and_eval(a, r_models[a], prompts[a])) for a in range(n_agents)]
            try:
                pairs = await asyncio.gather(*jobs)
            except BaseException:
                for job in jobs:
                    job.cancel()
                for t in inflight.values():
                    t.cancel()
                await asyncio.gather(*jobs, *inflight.values(), return_exceptions=True)
                raise
            replies.clear()
            resps = [p[0] for p in pairs]
            round_steps = [p[1] for p in pairs]
        else:
            jobs = [asyncio.create_task(request(r_idx, a, prompts[a])) for a in range(n_agents)]
            try:
                resps = await asyncio.gather(*jobs)
            except BaseException:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                raise
            replies.clear()
            round_steps = await adapter.eval_round(r_idx, r_models, resps)
        if [st["agent_idx"] for st in round_steps] != list(range(n_agents)):
            raise ValueError("Evaluator returned missing or out-of-order agents")
        for st in round_steps:
            a = int(st["agent_idx"])
            st["temperature"] = temps[a]
            st["model_id"] = resps[a].openrouter_id
            st["reasoning_effort"] = resps[a].reasoning_effort
            st["usage_estimated"] = resps[a].usage_estimated
            if cond.prompt_postures:
                st["prompt_posture"] = postures[a]
            board.append(st)
            own[a].append(st)
        if journal:
            journal.commit_round(r_idx, round_steps)

    best = max((s for s in board if s.get(adapter.valid_key)), key=adapter.rank_key, default=None)
    emergent = await asyncio.to_thread(
        compute_emergent_swarm_metrics, cond.roster, board, adapter.code_feat_fn, adapter.valid_key, best
    )
    rec = await adapter.finalize(cond, board, best, emergent, time.perf_counter() - t0)
    rec["wall_time_s"] = time.perf_counter() - t0
    rec["context"] = "compact" if compact else "full"
    if cond.temperatures:
        rec["temperatures"] = list(temps)
    if cond.prompt_postures:
        rec["prompt_postures"] = list(postures)
    return rec
