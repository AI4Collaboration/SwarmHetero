"""Check the shared summary index against source changes and interrupted merges."""

import gzip
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swarm_diversity import archive
from swarm_diversity.analysis import _load_run_summaries
from swarm_diversity.plan import Study, consolidate, plan


class ArchiveTests(unittest.TestCase):
    cid = "V3_N3_K3_DKG"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "index"
        env = patch.dict(os.environ, SWARM_ANALYSIS_CACHE=str(self.cache), SWARM_DISABLE_DISK_CACHE="0")
        env.start()
        self.addCleanup(env.stop)
        self.study = Study("adrs", "v3_n3", "trial", ["a", "b"], [self.cid])
        self.steps = [{"round_idx": i // 3 + 1, "agent_idx": i % 3, "code": "a" * 100} for i in range(12)]

    def record(self, task):
        return dict(condition_id=self.cid, task_name=task, protocol="same", steps=self.steps)

    def test_fast_and_compact_archives_are_interoperable(self):
        path = self.root / "runs.jsonl.gz"
        expected = [self.record("a"), self.record("b")]
        for setting in ("0", "1"):
            with patch.dict(os.environ, SWARM_COMPACT_GZIP=setting):
                archive.write_deterministic_gz(path, expected)
                self.assertFalse(archive.write_deterministic_gz(path, expected))
                self.assertEqual(list(archive.iter_jsonl_records(path)), expected)
                with gzip.open(path) as f:
                    self.assertEqual(list(map(json.loads, f)), expected)

    def test_preview_and_analysis_share_index_and_recover_from_corruption(self):
        source = self.root / "runs.jsonl"
        source.write_text(json.dumps(self.record("a")))
        self.assertEqual(plan(self.study, self.root, "same").calls, 12)
        archive._load.cache_clear()
        with patch.object(archive, "iter_jsonl_records", side_effect=AssertionError("decoded twice")):
            self.assertEqual(_load_run_summaries(source)[0]["_run_status"], "complete")
        index, = self.cache.glob("*.idx")
        index.write_bytes(b"[]" + b" " * 64)
        archive._load.cache_clear()
        self.assertEqual(_load_run_summaries(source)[0]["task_name"], "a")
        old = source.stat()
        replacement = self.root / "replacement"
        replacement.write_text(json.dumps(self.record("b")))
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(source)
        self.assertEqual(plan(self.study, self.root, "same").pending, [("a", self.cid)])
        self.assertEqual(len(list(self.cache.glob("*.idx"))), 1)

    def test_merge_indexes_only_winners_and_preserves_payload(self):
        path = self.root / "runs.jsonl.gz"
        rows = [self.record("b"), self.record("a")]
        rows[0].update(best_code="中文\n" * 500000, integer=2**99)
        archive.write_deterministic_gz(path, [dict(rows[1], steps=[], _run_status="complete")])
        self.assertEqual(plan(self.study, self.root, "same").calls, 24)
        records = self.root / ".records"
        records.mkdir()
        for i, row in enumerate(rows):
            (records / f"{i}.json").write_text(json.dumps(row, ensure_ascii=False))
        self.assertEqual(consolidate(self.root, "task_name"), 2)
        self.assertEqual(list(records.iterdir()), [])
        with gzip.open(path) as f:
            self.assertEqual(list(map(json.loads, f)), rows[::-1])
        with patch.object(archive, "iter_jsonl_records", side_effect=AssertionError("read after merge")):
            self.assertEqual(plan(self.study, self.root, "same").pending, [])
            self.assertNotIn("best_code", _load_run_summaries(path)[1])
        self.assertFalse(archive.write_deterministic_gz(path, rows[::-1]))
        self.assertEqual(path.read_bytes()[4:8], bytes(4))

    def test_failed_merge_keeps_committed_records_and_original_archive(self):
        path = self.root / "runs.jsonl.gz"
        archive.write_deterministic_gz(path, [self.record("a")])
        original = path.read_bytes()
        record = self.root / ".records/b.json"
        record.parent.mkdir()
        record.write_text(json.dumps(self.record("b")))
        with patch.object(archive.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                consolidate(self.root, "task_name")
        self.assertTrue(record.exists())
        self.assertEqual(path.read_bytes(), original)

    def test_nonfinite_values_and_incompatible_protocols(self):
        path = self.root / "runs.jsonl.gz"
        archive.write_deterministic_gz(path, [dict(self.record("a"), score=float("nan"))])
        self.assertTrue(math.isnan(_load_run_summaries(path)[0]["score"]))
        with self.assertRaisesRegex(ValueError, "Protocol changed"):
            plan(self.study, self.root, "different")
        (self.root / "runs.jsonl").write_text(json.dumps(dict(self.record("a"), protocol="different")))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            consolidate(self.root, "task_name")
