"""Lossless JSONL archives and a shared planning/analysis index, never inside results/."""

from __future__ import annotations

import filecmp
import gzip
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from swarm_diversity.config import CONDITIONS_BY_ID, ConditionSpec
from swarm_diversity.progress import digest

try:
    from isal import igzip
except ImportError:  # A source checkout supports previews before installation.
    igzip = None

try:
    import msgspec
except ImportError:
    msgspec = None


def decode_json(data: bytes):
    if msgspec is None:
        return json.loads(data)
    try:
        return msgspec.json.decode(data)
    except msgspec.DecodeError:
        # Legacy Python archives may contain NaN/Infinity. Keep the values so
        # downstream finite-score checks can exclude them just as before.
        return json.loads(data)


def iter_jsonl_records(path: Path) -> Iterator[dict[str, Any]]:
    """Missing sources are normal; silently dropping corrupt runs is not."""
    if not path.exists():
        return
    stream = (igzip or gzip).open(path, "rb") if path.suffix == ".gz" else path.open("rb")
    with io.BufferedReader(stream, 1024 * 1024) as reader:
        for num, line in enumerate(reader, 1):
            if line.isspace():
                continue
            try:
                record = decode_json(line)
                if not isinstance(record, dict):
                    raise ValueError("run must be an object")
            except ValueError as exc:
                raise ValueError(f"Invalid record at {path}:{num}; repair before resuming") from exc
            yield record


def encode_record(record: dict) -> bytes:
    # Match the existing JSONL representation, including nonfinite legacy values.
    return (json.dumps(record) + "\n").encode()


def write_archive(out_gz: Path, lines: Iterable[bytes]) -> bool:
    """Publish only after the full gzip stream has been closed successfully."""
    compact = igzip is None or os.environ.get("SWARM_COMPACT_GZIP") == "1"
    writer, level = (gzip.GzipFile, 6) if compact else (igzip.IGzipFile, 3)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_gz.parent, delete=False) as raw:
        tmp = Path(raw.name)
        try:
            with writer(filename="", mode="wb", compresslevel=level, fileobj=raw, mtime=0) as gz:
                for line in lines:
                    gz.write(line)
            raw.flush()
            if out_gz.exists() and filecmp.cmp(tmp, out_gz, shallow=False):
                return False
            os.replace(tmp, out_gz)
            return True
        finally:
            tmp.unlink(missing_ok=True)


def write_deterministic_gz(out_gz: Path, records: Iterable[dict[str, Any]]) -> bool:
    return write_archive(out_gz, (encode_record(r) for r in records))


def count_transport_errors(rec: dict[str, Any]) -> int:
    return sum(
        1 for s in rec.get("steps", [])
        if s.get("finish_reason") in ("error", "http_error")
        or (not s.get("code") and not s.get("board_note") and
            s.get("completion_tokens") == 0 and s.get("estimated_usd") == 0.0)
    )


def run_status(record: dict, cond: ConditionSpec) -> str:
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


def summary(record: dict) -> dict:
    """Validate the entire trace before stripping it, not after."""
    cond = CONDITIONS_BY_ID.get(record.get("condition_id"))
    row = {k: v for k, v in record.items() if k not in ("steps", "best_code", "_has_steps", "_run_status")}
    if "steps" in record:
        row["_has_steps"] = True
        row["_run_status"] = run_status(record, cond) if cond else None
    return row


# Bump the version when changing the status criteria or the projection.
_SCHEMA = digest(["summary-v2", {k: (c.mode, c.rounds, c.swarm_size) for k, c in CONDITIONS_BY_ID.items()}])


def _identity(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size


def _index_path(path: Path) -> Path | None:
    if os.environ.get("SWARM_DISABLE_DISK_CACHE") == "1":
        return None
    folder = (os.environ.get("SWARM_ANALYSIS_CACHE") or os.environ.get("SWARM_PLAN_CACHE")
              or "/tmp/bmk_cache/summary_idx")
    # One slot per source, including across atomic replacements.
    return Path(folder) / f"{digest(str(path))}.idx"


def _write_index(index: Path | None, identity: tuple, rows: list[dict]) -> None:
    if index is None:
        return
    tmp = None
    try:
        index.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(rows, separators=(",", ":")).encode()
        with tempfile.NamedTemporaryFile(dir=index.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(digest([_SCHEMA, identity, hashlib.sha256(payload).hexdigest()]).encode())
            f.write(payload)
        os.replace(tmp, index)
    except OSError:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def index_merged(path: Path, rows: list[dict]) -> None:
    """Use already validated winners, without reading the new gzip back."""
    _write_index(_index_path(path.resolve()), _identity(path), rows)


@lru_cache(maxsize=64)
def _load(path: Path, index: Path | None, identity: tuple) -> list[dict]:
    if index is not None:
        try:
            with index.open("rb") as f:
                expected, payload = f.read(64), f.read()
            if expected == digest([_SCHEMA, identity, hashlib.sha256(payload).hexdigest()]).encode():
                return decode_json(payload)
        except (OSError, ValueError):
            pass
    rows = [summary(r) for r in iter_jsonl_records(path)]
    if _identity(path) != identity:
        raise ValueError(f"Archive changed while scanning {path}; retry")
    _write_index(index, identity, rows)
    return rows


def load_summaries(path: Path) -> list[dict]:
    try:
        identity = _identity(path)
    except FileNotFoundError:
        return []
    path = path.resolve()
    return _load(path, _index_path(path), identity)


def preload_summaries(paths: Iterable[Path]) -> None:
    files = [p for p in dict.fromkeys(paths) if p.is_file()]
    if len(files) > 1:
        with ThreadPoolExecutor(max_workers=min(len(files), os.cpu_count() or 1, 4)) as pool:
            list(pool.map(load_summaries, files))
