"""One source of truth for previews, execution, and recovery of old CPU shards."""

from __future__ import annotations

import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from pathlib import Path

from swarm_diversity.archive import (
    count_transport_errors, decode_json, encode_record, index_merged, iter_jsonl_records,
    load_summaries, run_status, summary, write_archive,
)
from swarm_diversity.protocol import resolve_chat_completions_url, resolve_model_id
from swarm_diversity.config import (
    ADRS_4_TASKS, ALPHAEVOLVE_16_TASKS, ALE_25_FAST_TASKS, ALE_SCALE8_TASKS, ALGOTUNE_SCALE12_NAMES, CONDITIONS_BY_ID,
    MODELS, PROMPT_POSTURES, RESULTS_DIR, SUITE_ID_MAP, TASKS_BY_NAME,
)
from swarm_diversity.progress import RunJournal, digest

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
DECOMP_AXES = {"independent": "v3_i3_r16", "neutral": "v3_n3_r16", "dkg_reps": "v3_n3r16_dkg_reps"}
PRIMARY_FOCUSED_BENCHMARKS = ("alphaevolve", "alebench")
FOCUSED_BENCHMARKS = ("alphaevolve", "alebench", "algotune")
FOCUSED = {"screen", "controls_prompt", "controls_decode", "combined", "focus", "communication", "three_axis", "decomp", "decomp_full"}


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
        if preset in ("decomp", "decomp_full") and bm in FOCUSED_BENCHMARKS:
            for tag, suite in DECOMP_AXES.items():
                ids = SUITE_ID_MAP[suite]
                if tag == "independent":
                    # 9 independent agents (3D+3K+3G) already supply all 27 DKG triplets; drop redundant I3_DKG.
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].k_families == 1]
                elif preset == "decomp" and tag == "neutral":
                    ids = [c for c in ids if CONDITIONS_BY_ID[c].k_families == 3]
                elif preset == "decomp" and tag == "dkg_reps":
                    ids = ids[:1]
                add(bm, suite, f"v3_three_axis_{sh}_{tag}", SCALE[bm], ids)
        elif preset in FOCUSED and bm in FOCUSED_BENCHMARKS:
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


def sources(directory: Path, *, summaries: bool = False, consumed: list[Path] | None = None):
    """Read a canonical archive, old per-core shards and unmerged atomic records."""
    read = load_summaries if summaries else iter_jsonl_records
    for src in _source_dirs(directory):
        for name in ("runs.jsonl.gz", "runs.jsonl"):
            yield from read(src / name)
        for file in sorted((src / ".records").glob("*.json")):
            record = decode_json(file.read_bytes())
            if consumed is not None and src == directory:
                consumed.append(file)
            yield summary(record) if summaries else record


def consolidate(directory: Path, task_key: str) -> int:
    """Preserve all conditions and prefer complete runs, never higher scores."""
    winners, consumed = {}, []
    # Shards need not be sorted. Retain summaries and offsets, not every step's code.
    with tempfile.TemporaryFile() as spool:
        for record in sources(directory, consumed=consumed):
            key = record["condition_id"], record[task_key]
            row = summary(record)
            status = row.get("_run_status", "partial") if key[0] in CONDITIONS_BY_ID else "complete"
            rank = (("complete", "flagged", "partial").index(status), count_transport_errors(record))
            if key in winners:
                old_rank, old_row, _ = winners[key]
                if old_row.get("protocol") != row.get("protocol"):
                    raise ValueError(f"Cannot merge incompatible protocols for {key}")
                if old_rank <= rank:
                    continue
            winners[key] = rank, row, spool.tell()
            spool.write(encode_record(record))
        if not winners:
            return 0
        ordered = [winners[k] for k in sorted(winners)]

        def lines():
            for _, _, offset in ordered:
                spool.seek(offset)
                yield spool.readline()

        path = directory / "runs.jsonl.gz"
        write_archive(path, lines())
        index_merged(path, [row for _, row, _ in ordered])
    for file in consumed:
        file.unlink()
    return len(winners)


@dataclass
class Plan:
    study: Study
    directory: Path
    pending: list[tuple[str, str]]
    calls: int
    saved: int
    flagged: int


def ordered_jobs(plans: list[Plan]) -> list[tuple[Plan, str, str]]:
    """Alternate families instead of dispatching an entire single-model arm at once."""
    queues = []
    for p in plans:
        # Each task's different treatments can reuse the prepared evaluator. Cycle
        # through rosters before starting more treatments of the same roster.
        repeats = Counter()
        priority = {}
        for i, cid in enumerate(p.study.conditions):
            condition = CONDITIONS_BY_ID[cid]
            roster = tuple(sorted(condition.roster))
            priority[cid] = (-condition.rounds * condition.swarm_size, repeats[roster], i)
            repeats[roster] += 1
        grouped = defaultdict(list)
        for task, cid in p.pending:
            grouped[task].append(cid)
        queues.append([[(p, task, cid) for cid in sorted(grouped[task], key=priority.get)]
                       for task in sorted(grouped)])
    # Interleave by task across studies. The client still gates every POST.
    return [job for row in zip_longest(*queues) for group in row if group for job in group]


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
        for row in sources(location, summaries=True):
            if location == directory and row.get("protocol") not in (None, protocol):
                raise ValueError(f"Protocol changed in {directory}; choose another results directory")
            key = row[study.task_key], row["condition_id"]
            if key in wanted:
                if row.get("_run_status") == "complete":
                    complete.add(key)
                elif row.get("_run_status") == "flagged":
                    flagged.add(key)
    flagged -= complete
    pending = [key for key in keys if key not in complete and (repair or key not in flagged)]
    remaining, saved = 0, 0
    has_checkpoints = (directory / ".progress").is_dir()
    for task, cid in pending:
        cond = CONDITIONS_BY_ID[cid]
        remaining += cond.swarm_size * cond.rounds
        if has_checkpoints:
            steps, replies = RunJournal(directory, task, study.condition(task, cid), protocol).restore()
            saved += len(steps) + len(replies)
    return Plan(study, directory, pending, remaining - saved, saved, len(flagged))
