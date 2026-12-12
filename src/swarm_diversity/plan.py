"""One source of truth for previews, execution, and recovery of old CPU shards."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from swarm_diversity.benchmarks import ADRS_4_TASKS, ALPHAEVOLVE_16_TASKS
from swarm_diversity.client import resolve_chat_completions_url, resolve_model_id
from swarm_diversity.config import (
    ALE_25_FAST_TASKS, ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, CONDITIONS_BY_ID,
    MODELS, PROMPT_POSTURES, RESULTS_DIR, SUITE_ID_MAP, TASKS_BY_NAME,
)
from swarm_diversity.progress import RunJournal, digest
from swarm_diversity.swarm import count_transport_errors, iter_jsonl_records, write_deterministic_gz

_PLAN_IDX_DIR = Path(os.environ.get("SWARM_PLAN_CACHE", "/tmp/bmk_cache/plan_idx"))
_MEM_PLAN_CACHE: dict[tuple[str, int, int], list[dict]] = {}

TASKS = {
    "adrs": ADRS_4_TASKS, "alphaevolve": ALPHAEVOLVE_16_TASKS,
    "algotune": list(TASKS_BY_NAME), "alebench": ALE_25_FAST_TASKS,
}
SCALE = {**TASKS, "algotune": ALGOTUNE_SCALE12_NAMES, "alebench": ALE_SCALE8_TASKS}
SHORT = dict(adrs="adrs", alphaevolve="ae", algotune="at", alebench="ale")
ISO = {"i12": "v3_i12_r4", "n6r8": "v3_n6_r8", "n3r16": "v3_n3_r16",
       "n24r2": "v3_n24_r2", "n48r1": "v3_n48_r1", "s1r48": "v3_s1_r48"}
AXES = {"neutral": "v3_n3_r16", "decode": "v3_n3r16_decode",
        "prompt_p1": "v3_n3r16_prompt_p1", "combined": "v3_n3r16_combined",
        "independent": "v3_i3_r16"}
PRIMARY_FOCUSED_BENCHMARKS = ("alphaevolve", "alebench")
FOCUSED_BENCHMARKS = ("alphaevolve", "alebench", "algotune")
FOCUSED = {"screen", "controls_prompt", "controls_decode", "combined", "focus", "communication", "three_axis"}


@dataclass(frozen=True)
class Study:
    benchmark: str
    suite: str
    name: str
    tasks: list[str]
    conditions: list[str]

    @property
    def task_key(self):
        return "problem_id" if self.benchmark == "alebench" else "task_name"

    def condition(self, task, cid):
        cond = CONDITIONS_BY_ID[cid]
        if not self.name.startswith("v3_three_axis_"):
            return cond
        # Rotate whole assignments, not just models, to preserve joint balance.
        shift = SCALE[self.benchmark].index(task) % 3

        def rotate(values):
            return values[shift:] + values[:shift]

        return replace(cond, roster=rotate(cond.roster), temperatures=rotate(cond.temperatures),
                       prompt_postures=rotate(cond.prompt_postures))


def studies(preset: str, benchmarks, tasks=None) -> list[Study]:
    selected = []

    def add(bm, suite, name, candidates, conditions=None):
        if bm not in benchmarks:
            return
        subset = [t for t in candidates if not tasks or t in tasks]
        if subset:
            selected.append(Study(bm, suite, name, subset, conditions or SUITE_ID_MAP[suite]))

    for bm in TASKS:
        sh = SHORT[bm]
        if preset == "smoke":
            task = "ae_erdos_minimum_overlap" if bm == "alphaevolve" else TASKS[bm][0]
            add(bm, "v3_n3", f"smoke_{sh}", [task], ["V3_N3_K1_DDD", "V3_N3_K3_DKG"])
        if preset in FOCUSED and bm in FOCUSED_BENCHMARKS:
            for tag, suite in AXES.items():
                if preset == "screen" and tag not in ("neutral", "decode", "prompt_p1"):
                    continue
                if preset == "controls_prompt" and tag != "prompt_p1":
                    continue
                if preset == "controls_decode" and tag != "decode":
                    continue
                if preset == "combined" and tag != "combined":
                    continue
                if preset == "focus" and tag not in ("neutral", "decode", "prompt_p1"):
                    continue
                if preset == "communication" and tag not in ("neutral", "independent"):
                    continue
                ids = SUITE_ID_MAP[suite]
                if preset == "screen" and tag in ("prompt_p1", "decode"):
                    # Compare the deployed recipes first; run fixed controls only for promising axes.
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].group_tag in
                           {"v3_n3r16_tdiv", "v3_n3r16_kw1_kp3"}]
                elif preset == "controls_prompt":
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].group_tag == "v3_n3r16_kw1_kp1"]
                elif preset == "controls_decode":
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].group_tag in {"v3_n3r16_t01", "v3_n3r16_t09"}]
                elif preset == "focus" and tag == "prompt_p1":
                    # Only single-family prompt controls are needed for substitution.
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].k_families == 1]
                add(bm, suite, f"v3_three_axis_{sh}_{tag}", SCALE[bm], ids)
        if preset in ("core", "all"):
            add(bm, "v3_n3", f"v3_{bm}_n3", TASKS[bm])
        if preset in ("scaling", "all"):
            add(bm, "v3_scale", f"v3_{bm}_scale", SCALE[bm])
            if bm in ("adrs", "alphaevolve"):
                add(bm, "v3_n18", "v3_openended_n18", SCALE[bm])
        if preset in ("wave2", "iso", "all"):
            for tag, suite in ISO.items():
                if preset != "wave2" or tag not in ("n6r8", "n3r16"):
                    add(bm, suite, f"v3_iso_{sh}_{tag}", SCALE[bm])
    unknown = set(tasks or ()) - {task for study in selected for task in study.tasks}
    if unknown or not selected:
        raise ValueError(f"No matching plan for the selected benchmarks/tasks: {sorted(unknown)}")
    return selected


def protocol_id(context: str, output_limit: int | None, repeat_id: int) -> str:
    """Version inputs that affect predictions, not concurrency, costs or task filters."""
    return digest({
        "harness": "fresh_v2", "context": context, "max_output": output_limit,
        "repeat_id": repeat_id, "endpoint": resolve_chat_completions_url(),
        "tasks": [asdict(t) for t in TASKS_BY_NAME.values()],
        "scale": SCALE,
        "reasoning": os.environ.get("SWARM_REASONING_EFFORT", "").strip().lower(),
        "models": {m: (resolve_model_id(m), spec.max_tokens, spec.reasoning) for m, spec in MODELS.items()},
        "postures": PROMPT_POSTURES,
        "conditions": [asdict(c) for c in CONDITIONS_BY_ID.values()],
    })


def sources(directory: Path):
    """Read a canonical archive, old per-core shards and unmerged atomic records."""
    directories = [directory, *sorted(directory.parent.glob(f"{directory.name}_c[0-9]*"))]
    if directory.name == "v3_openended_n18":
        directories.extend(directory.parent / f"v3_{bm}_n18" for bm in ("adrs", "alphaevolve"))
    for src in directories:
        for name in ("runs.jsonl.gz", "runs.jsonl"):
            yield from iter_jsonl_records(src / name)
        for file in sorted((src / ".records").glob("*.json")):
            yield json.loads(file.read_bytes())


def run_status(record: dict, cond) -> str:
    steps = record.get("steps", [])
    if (record.get("total_calls", len(steps)) != len(steps) or
            record.get("mode", cond.mode) != cond.mode or
            len(steps) != cond.swarm_size * cond.rounds):
        return "partial"
    if any(
        s.get("round_idx") != i // cond.swarm_size + 1 or s.get("agent_idx") != i % cond.swarm_size
        for i, s in enumerate(steps)
    ):
        return "partial"
    if count_transport_errors(record) >= len(steps) / 4 or any(
        s.get("finish_reason") in ("http_error", "error") and
        any(token in str(s.get("error")) for token in ("401", "403")) for s in steps
    ):
        return "flagged"
    return "complete"


def consolidate(directory: Path, task_key: str) -> int:
    """Preserve all conditions and prefer complete runs, never higher scores."""
    records = {}
    quality = {}
    for r in sources(directory):
        key = r["condition_id"], r[task_key]
        if key in records and records[key].get("protocol") != r.get("protocol"):
            raise ValueError(f"Cannot merge incompatible protocols for {key}")
        cond = CONDITIONS_BY_ID.get(key[0])
        status = run_status(r, cond) if cond else "complete"
        rank = (("complete", "flagged", "partial").index(status), count_transport_errors(r))
        if key not in records or rank < quality[key]:
            records[key], quality[key] = r, rank
    if records:
        write_deterministic_gz(directory / "runs.jsonl.gz", (records[k] for k in sorted(records)))
        for path in (directory / ".records").glob("*.json"):
            path.unlink()
    return len(records)


@dataclass
class Plan:
    study: Study
    directory: Path
    pending: list[tuple[str, str]]
    calls: int
    saved: int
    flagged: int


def _cached_plan_rows(file_path: Path, task_key: str) -> list[dict]:
    """Stat-validated index of `(condition_id, task, protocol, status)` for fast dry-runs."""
    if not file_path.exists():
        return []
    st = file_path.stat()
    resolved = str(file_path.resolve())
    mkey = (resolved, st.st_mtime_ns, st.st_size)
    if (hit := _MEM_PLAN_CACHE.get(mkey)) is not None:
        return hit
    use_disk = os.environ.get("SWARM_DISABLE_DISK_CACHE") != "1"
    idx_file = None
    if use_disk:
        h = hashlib.sha256(f"plan_v1:{resolved}:{st.st_mtime_ns}:{st.st_size}".encode()).hexdigest()[:28]
        idx_file = _PLAN_IDX_DIR / f"{h}.json"
        if idx_file.is_file():
            try:
                rows = json.loads(idx_file.read_bytes())
                _MEM_PLAN_CACHE[mkey] = rows
                return rows
            except Exception:
                pass
    rows = []
    for r in iter_jsonl_records(file_path):
        cid = r["condition_id"]
        cond = CONDITIONS_BY_ID.get(cid)
        rows.append({
            "cid": cid,
            "task_name": r.get("task_name"),
            "problem_id": r.get("problem_id"),
            "protocol": r.get("protocol"),
            "status": run_status(r, cond) if cond else "complete",
        })
    _MEM_PLAN_CACHE[mkey] = rows
    if idx_file is not None:
        try:
            idx_file.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="wb", dir=idx_file.parent, delete=False) as tf:
                tmp = Path(tf.name)
                tf.write(json.dumps(rows, separators=(",", ":")).encode("utf-8"))
            os.replace(tmp, idx_file)
        except OSError:
            pass
    return rows


def _source_dirs(directory: Path) -> list[Path]:
    directories = [directory, *sorted(directory.parent.glob(f"{directory.name}_c[0-9]*"))]
    if directory.name == "v3_openended_n18":
        directories.extend(directory.parent / f"v3_{bm}_n18" for bm in ("adrs", "alphaevolve"))
    return directories


def plan(study: Study, directory: Path, protocol: str, *, archive: bool = False, repair: bool = False) -> Plan:
    keys = [(t, c) for t in study.tasks for c in study.conditions]
    wanted = set(keys)
    complete, flagged = set(), set()
    # Legacy coverage is for skipping only. Never write through to the published data.
    locations = [directory]
    if archive and directory != RESULTS_DIR / study.name:
        locations.append(RESULTS_DIR / study.name)
    for location in locations:
        for src in _source_dirs(location):
            for name in ("runs.jsonl.gz", "runs.jsonl"):
                for row in _cached_plan_rows(src / name, study.task_key):
                    cid, task, proto, status = row["cid"], row[study.task_key], row["protocol"], row["status"]
                    if location == directory and proto not in (None, protocol):
                        raise ValueError(f"Protocol changed in {directory}; choose another results directory")
                    key = task, cid
                    if key in wanted:
                        if status == "complete":
                            complete.add(key)
                        elif status == "flagged":
                            flagged.add(key)
            for file in sorted((src / ".records").glob("*.json")):
                record = json.loads(file.read_bytes())
                cid = record["condition_id"]
                key = record[study.task_key], cid
                if location == directory and record.get("protocol") not in (None, protocol):
                    raise ValueError(f"Protocol changed in {directory}; choose another results directory")
                if key in wanted:
                    status = run_status(record, CONDITIONS_BY_ID[cid])
                    if status == "complete":
                        complete.add(key)
                    elif status == "flagged":
                        flagged.add(key)
    flagged -= complete
    pending = [key for key in keys if key not in complete and (repair or key not in flagged)]
    remaining, saved = 0, 0
    for task, cid in pending:
        cond = study.condition(task, cid)
        remaining += cond.swarm_size * cond.rounds
        if (directory / ".progress").exists():
            steps, replies = RunJournal(directory, task, cond, protocol).restore()
            saved += len(steps) + len(replies)
    return Plan(study, directory, pending, remaining - saved, saved, len(flagged))
