#!/usr/bin/env python3
"""Generate the independent-trio report from four historical archives, with stdlib only."""
import gzip
import hashlib
import io
import json
import subprocess
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "e7c41628a36786d92bcc5c0b916349db09585123c22536978311de696ad49a21"
FAMILIES = ("deepseek", "kimi", "glm")
# Suite key, display name, expected number of independent mixed tasks, gzip SHA-256.
SUITES = (
    ("ae", "AlphaEvolve", 5, "3972c8224cae4550f0862f5aa6fedd995843ed198b71735105cf3a3f4405072b"),
    ("ale", "ALE-Bench", 8, "ebb75ef0ddc5b32342dc456c0836b131d119ac0f6a7b28f72dd49b0a8f9c1983"),
    ("adrs", "ADRS", 4, "54d8ed42f5d0d621d602f0b58a1463a30ea3c97f44bfa87c074513e5fa7b3648"),
    ("at", "AlgoTune", 12, "8d3ff70c69852ab4f8810f212167cd3c22ff8adc950e4d6a933f2f26e4dd0186"),
)


def dev_key(suite, run, step):
    if suite == "ale":
        if not step["pub_has_ac"]:
            return ()
        value = float(step["pub_mean_ac_score"])
        if run["score_type"] == "minimize":
            value = -value if value > 0 else -1e18
        return int(step["pub_all_ac"]), int(step["pub_ac_count"]), value
    if not step["dev_valid"]:
        return ()
    return (float(step["dev_speedup" if suite == "at" else "dev_score"]),)


def compare(suite, run):
    roster, steps = run["roster"], run["steps"]
    if (run["mode"], run["swarm_size"], run["rounds"], run["total_calls"]) != ("independent", 12, 4, 48):
        raise ValueError("Unexpected experiment design")
    if Counter(roster) != Counter(FAMILIES * 4):
        raise ValueError("Expected four agents per family")
    cells = sorted((s["agent_idx"], s["round_idx"]) for s in steps)
    if cells != list(product(range(12), range(1, 5))):
        raise ValueError("Incomplete or duplicate steps")
    if any(s["model_short_id"] != roster[s["agent_idx"]] for s in steps):
        raise ValueError("Roster mismatch")
    best = [max(dev_key(suite, run, s) for s in steps if s["agent_idx"] == i) for i in range(12)]
    # Rank in half-seat units first, so all win/loss comparisons use integer arithmetic.
    ranks = [sum(2 * (x > y) + (x == y) for y in best) for x in best]
    groups = [[r for r, f in zip(ranks, roster) if f == family] for family in FAMILIES]
    same = sum(max(t) for g in groups for t in combinations(g, 3))
    mixed = sum(max(t) for t in product(*groups))
    errors = sum(s.get("finish_reason") == "error" for s in steps)
    return same * 100 / (24 * 12), mixed * 100 / (24 * 64), (mixed * 12 - same * 64) * 100 / (24 * 12 * 64), errors


def rows():
    for suite, name, count, digest in SUITES:
        path = f"results/v3_iso_{suite}_i12/runs.jsonl.gz"
        raw = subprocess.check_output(["git", "show", f"{SNAPSHOT}:{path}"], cwd=ROOT)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch for {path}")
        seen = set()
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as stream:
            for line in stream:
                run = json.loads(line)
                if run["condition_id"] != "V3_I12_K3_DKG4":
                    continue
                task = run.get("task_name") or run["problem_id"]
                if task in seen:
                    raise ValueError(f"Repeated task {task}")
                seen.add(task)
                yield name, task, *compare(suite, run)
        if len(seen) != count:
            raise ValueError(f"Expected {count} tasks for {name}")


def report(data):
    gains = [row[4] for row in data]
    wins = sum(x > 0 for x in gains)
    losses = sum(x < 0 for x in gains)
    clean = [row[4] for row in data if row[5] == 0]
    without_at = [row[4] for row in data if row[0] != "AlgoTune"]
    print("# Selecting from independent agents\n")
    print(f"**Mixed trios ranked higher on {wins} of {len(data)} tasks.** "
          f"Same-family trios ranked higher on {losses}. There were {len(data)-wins-losses} ties. "
          f"Across tasks, the mean gain was **{mean(gains):+.2f} development percentile points**.\n")
    print("All 29 tasks used independent agents. Each agent could refine its own work over "
          "four rounds and had no access to peer solutions or notes. The win count measures "
          "what happened when we regrouped the finished submissions for selection.\n")
    print("## How we counted a win\n")
    print("For each task we kept the best development submission from each of four DeepSeek, "
          "four Kimi and four GLM agents. We ranked the 12 submissions within the task. "
          "The percentile counts all lower scores plus half of tied scores, including the "
          "submission itself, divided by 12 and multiplied by 100. All-invalid histories rank last.\n")
    print("We picked the best submission in each of 64 possible mixed trios (one from each family) "
          "and each of 12 possible same-family trios. Each agent has the same chance of inclusion "
          "under both rules. A positive difference in average winner percentile counts as one "
          "mixed win. Each task gets one vote.\n")
    print(f"The mean gain was {mean(clean):+.2f} on the {len(clean)} tasks without transport errors "
          f"and {mean(without_at):+.2f} on the {len(without_at)} tasks outside AlgoTune. "
          "These exploratory comparisons use development scores for both selection and evaluation. "
          "They leave the effect of communication and performance on held-out tests open.\n")
    print("## Task results\n")
    print("The last column counts calls with `finish_reason=error` out of 48. Values are rounded after comparing.\n")
    print("| Suite | Task | Same family | Mixed | Difference | Errors |")
    print("|---|---|---:|---:|---:|---:|")
    for name, task, same, mixed, delta, errors in data:
        print(f"| {name} | `{task}` | {same:.2f} | {mixed:.2f} | {delta:+.2f} | {errors} |")
    print("\n## Reproduce\n")
    print(f"From a clone with [the archived inputs](https://github.com/AI4Collaboration/SwarmHetero/tree/{SNAPSHOT}/results) "
          "in its Git history, run [the replay](../../scripts/replay_independent.py) with Python 3.10+ and Git. "
          "It checks the four compressed archives and reads only `V3_I12_K3_DKG4` records for the analysis. "
          "It never runs submitted programs or calls a model.\n")
    print("```bash\npython3 scripts/replay_independent.py\n```")


if __name__ == "__main__":
    report(list(rows()))
