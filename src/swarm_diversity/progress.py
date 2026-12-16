"""Local, atomic checkpoints. Never cache across agents, tasks or replicates."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import IO

from swarm_diversity.protocol import LLMResponse
from swarm_diversity.config import ConditionSpec

try:
    import msgspec
except ImportError:
    msgspec = None


def acquire_runner_lock(out_dir: Path, label: str) -> IO[str]:
    import fcntl
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = open(out_dir / ".runner.lock", "w", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        print(f"[{label}] {out_dir} is already locked by another process; exiting.", flush=True)
        sys.exit(1)
    return fp


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if msgspec is not None:
        try:
            payload = msgspec.json.encode(value)
        except (TypeError, ValueError, OverflowError):
            payload = json.dumps(value, ensure_ascii=False).encode()
    else:
        payload = json.dumps(value, ensure_ascii=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class RunJournal:
    """Only the current round needs replies; all earlier rounds store scored steps.

    Committing the evaluated round before deleting its replies makes either
    side of a crash recoverable without buying the same completions again.
    """

    def __init__(self, directory: Path, task: str, cond: ConditionSpec, protocol: str):
        self.protocol = protocol
        self.cond = cond
        key = digest([task, cond.condition_id])
        self.path = directory / ".progress" / key
        self.finished = directory / ".records" / f"{key}.json"

    def _read(self, file: Path):
        raw = file.read_bytes()
        data = msgspec.json.decode(raw) if msgspec is not None else json.loads(raw)
        if data["protocol"] != self.protocol:
            raise ValueError(f"Checkpoint configuration mismatch: {file}")
        return data["value"]

    def _save(self, file: Path, value) -> None:
        atomic_json(file, {"protocol": self.protocol, "value": value})

    def restore(self) -> tuple[list[dict], dict[int, LLMResponse]]:
        board = []
        if not self.path.exists():
            return board, {}
        for r in range(1, self.cond.rounds + 1):
            completed = self.path / f"round-{r}.json"
            if not completed.exists():
                replies = {}
                for a in range(self.cond.swarm_size):
                    file = self.path / f"reply-{r}-{a}.json"
                    if file.exists():
                        replies[a] = LLMResponse(**self._read(file))
                return board, replies
            steps = self._read(completed)
            if len(steps) != self.cond.swarm_size or any(
                s["agent_idx"] != a or s["round_idx"] != r or
                s["model_short_id"] != self.cond.model_for(r, a)
                for a, s in enumerate(steps)
            ):
                raise ValueError(f"Inconsistent checkpoint: {completed}")
            board.extend(steps)
        return board, {}

    def reply(self, r: int, a: int, response: LLMResponse) -> None:
        self._save(self.path / f"reply-{r}-{a}.json", {**response.to_dict(), "reasoning": ""})

    def commit_round(self, r: int, steps: list[dict]) -> None:
        self._save(self.path / f"round-{r}.json", steps)
        for a in range(self.cond.swarm_size):
            (self.path / f"reply-{r}-{a}.json").unlink(missing_ok=True)

    def finish(self, record: dict) -> None:
        # Consolidate these records into runs.jsonl.gz once per output directory.
        atomic_json(self.finished, {**record, "protocol": self.protocol})
        if self.path.exists():
            for file in self.path.glob("*.json"):
                file.unlink()
            self.path.rmdir()
