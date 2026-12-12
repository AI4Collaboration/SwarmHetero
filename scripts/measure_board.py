"""Count board text on saved trajectories. No model, solver, or evaluator runs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swarm_diversity.benchmarks import ALEBenchAdapter, AlgoTuneAdapter
from swarm_diversity.config import RESULTS_DIR
from swarm_diversity.swarm import compact_board, iter_jsonl_records, render_blackboard


def compare(tag, count):
    totals = Counter()
    for run in iter_jsonl_records(RESULTS_DIR / f"v3_iso_{tag}_n3r16/runs.jsonl.gz"):
        if tag == "ale":
            # Only ranking needs to know the direction; never load the judge.
            obj = SimpleNamespace(prob=SimpleNamespace(score_type=run["score_type"]))
            cls = ALEBenchAdapter
        else:
            obj = None
            cls = AlgoTuneAdapter
        adapter = SimpleNamespace(
            score_key=cls.score_key, valid_key=cls.valid_key, code_lang=cls.code_lang,
            rank_key=lambda step: cls.rank_key(obj, step),
        )
        n = run["swarm_size"]
        totals["runs"] += 1
        for start in range(0, len(run["steps"]), n):
            history = run["steps"][:start]
            prefix = compact_board(history, adapter, n)
            for a in range(n):
                full = render_blackboard(history, a, cls.score_key, cls.valid_key, cls.code_lang,
                                         max_top_solutions=n, max_recent_notes=12, rank_key_fn=adapter.rank_key)
                compact = prefix
                if history:
                    last = history[-n + a]
                    if last.get("code") and not last.get(cls.valid_key):
                        compact += f"\nYour last submission failed: {last.get('error', '')[:320]}"
                totals.update(boards=1, full=count(full), compact=count(compact))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", help="Optional tiktoken encoding, e.g. o200k_base. Defaults to characters.")
    args = parser.parse_args()
    count = len
    if args.encoding:
        import tiktoken
        tokenizer = tiktoken.get_encoding(args.encoding)
        count = lambda text: len(tokenizer.encode_ordinary(text))
    total = sum((compare(tag, count) for tag in ("at", "ale")), Counter())
    if not total["full"]:
        sys.exit("No 3x16 board histories found.")
    print(f"{total['runs']} stored runs, {total['boards']} boards ({args.encoding or 'characters'}): "
          f"{total['full']:,} -> {total['compact']:,} ({1 - total['compact']/total['full']:.1%} less board text)")
