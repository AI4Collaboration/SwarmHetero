#!/usr/bin/env python3
"""Replay independent trios on dev and archived held-out scores, with stdlib only."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "e7c41628a36786d92bcc5c0b916349db09585123c22536978311de696ad49a21"
OOD_SNAPSHOT = "42fe38d9cadd5a105249b4ef82f31c5a97211955a8d8e697ea2e963ef48b47e5"
OOD_PATH = "results/v3_analysis/per_agent_ood_eval.json"
TIMING_PATH = "results/v3_analysis/algotune_fresh_v2_audit.json"
CONDITION = "V3_I12_K3_DKG4"
FAMILIES = ("deepseek", "kimi", "glm")
# Suite key, display name, expected number of independent mixed tasks, gzip SHA-256.
SUITES = (
    ("ae", "AlphaEvolve", 5, "3972c8224cae4550f0862f5aa6fedd995843ed198b71735105cf3a3f4405072b"),
    ("ale", "ALE-Bench", 8, "ebb75ef0ddc5b32342dc456c0836b131d119ac0f6a7b28f72dd49b0a8f9c1983"),
    ("adrs", "ADRS", 4, "54d8ed42f5d0d621d602f0b58a1463a30ea3c97f44bfa87c074513e5fa7b3648"),
    ("at", "AlgoTune", 12, "8d3ff70c69852ab4f8810f212167cd3c22ff8adc950e4d6a933f2f26e4dd0186"),
)


def dev_key(suite, run, step):
    """Match the archive's dev ordering. Empty tuples rank below valid submissions."""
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


# Each side averages roster means, not individual wins or different-sized pools.
CONTRASTS = {
    "Pooled": (("DKG",), ("DDD", "KKK", "GGG")),
    "vs DDD": (("DKG",), ("DDD",)),
    "vs KKK": (("DKG",), ("KKK",)),
    "vs GGG": (("DKG",), ("GGG",)),
    "KG": (("KKG", "KGG"), ("KKK", "GGG")),
    "DK": (("DDK", "DKK"), ("DDD", "KKK")),
    "DG": (("DDG", "DGG"), ("DDD", "GGG")),
}


def read_blob(ref, path, digest):
    raw = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Input checksum mismatch for {path}")
    return raw


def midranks(values):
    """Exact percentile points. Include self in the tie count."""
    return [Fraction(100 * sum(2 * (x > y) + (x == y) for y in values), 2 * len(values))
            for x in values]


@dataclass(frozen=True)
class Trio:
    roster: str
    members: tuple[int, int, int]
    winner: int  # Index into the task's 12 dev choices.


def freeze(roster, keys, rounds):
    """Choose by dev alone. Ties follow archive order, earliest round then agent."""
    letters = ["DKG"[FAMILIES.index(m)] for m in roster]
    order = [(key, -r, -i) for i, (key, r) in enumerate(zip(keys, rounds))]
    trios = []
    for members in combinations(range(12), 3):
        label = "".join(sorted((letters[i] for i in members), key="DKG".index))
        trios.append(Trio(label, members, max(members, key=order.__getitem__)))
    return tuple(trios)


def roster_means(trios, ranks):
    by_roster = defaultdict(list)
    for trio in trios:
        by_roster[trio.roster].append(ranks[trio.winner])
    return {name: mean(values) for name, values in by_roster.items()}


def contrasts(scores):
    return {label: mean(scores[k] for k in lhs) - mean(scores[k] for k in rhs)
            for label, (lhs, rhs) in CONTRASTS.items()}


def select(suite, run):
    roster, steps = run["roster"], run["steps"]
    if (run["mode"], run["swarm_size"], run["rounds"], run["total_calls"]) != ("independent", 12, 4, 48):
        raise ValueError("Unexpected experiment design")
    if Counter(roster) != Counter(FAMILIES * 4):
        raise ValueError("Expected four agents per family")
    cells = [(s["round_idx"], s["agent_idx"]) for s in steps]
    if cells != list(product(range(1, 5), range(12))):
        raise ValueError("Incomplete, duplicated or out-of-order steps")
    if any(s["model_short_id"] != roster[s["agent_idx"]] for s in steps):
        raise ValueError("Roster mismatch")
    # max keeps the first best round, as does the historical per-agent cache builder.
    best = [max(steps[i::12], key=lambda s: dev_key(suite, run, s)) for i in range(12)]
    keys = [dev_key(suite, run, s) for s in best]
    trios = freeze(roster, keys, [s["round_idx"] for s in best])
    return best, keys, trios


def load_scores():
    cache = json.loads(read_blob(
        OOD_SNAPSHOT, OOD_PATH, "445af8aab7a03f9d88a39b67da3427c149129413d1e57fe6bc6fa87f7d04dcfe"
    ))
    audit = json.loads(read_blob(
        SNAPSHOT, TIMING_PATH, "5bf523bdff5805c0b3f20d4b3917471ab7faba2001ddbea5ee3d1727eedaae50"
    ))
    if cache["schema_version"] != 1 or audit["timing_protocol"] != "fresh_v2":
        raise ValueError("Unexpected evaluation protocol")
    # Only the independent mixed condition belongs to this 12-agent comparison.
    scores = {"ae": cache["alphaevolve"]["i12"], "adrs": cache["adrs"]["i12"]}
    timing = {r["task_name"]: r for r in audit["runs"]
              if r["topo"] == "I12_R4" and r["condition_id"] == CONDITION}
    return scores, timing


def outcomes(suite, task, run, best, keys, cache, timing):
    """Match exact seats. Run-level scores only apply to the recorded champion."""
    values, inferred = [None] * 12, set()
    for i, step in enumerate(best):
        entry = cache.get(suite, {}).get(f"{task}|{CONDITION}|{i}")
        if entry is None:
            continue
        if (entry["model"] != step["model_short_id"] or not entry["dev_valid"]
                or (entry["dev_score"],) != keys[i]
                or entry.get("round_idx", step["round_idx"]) != step["round_idx"]):
            raise ValueError(f"Cache mismatch on {task}, agent {i}")
        if "round_idx" not in entry:
            tied = {s["code"] for s in run["steps"][i::12] if dev_key(suite, run, s) == keys[i]}
            if len(tied) > 1:
                inferred.add(i)
        values[i] = entry["ood_score"]

    i = run["best_agent_idx"]
    champion = max(range(12), key=lambda a: (keys[a], -best[a]["round_idx"], -a))
    if (i != champion or not keys[i] or run["best_round_idx"] != best[i]["round_idx"]
            or run["best_model"] != best[i]["model_short_id"]
            or ("best_code" in run and run["best_code"] != best[i]["code"])):
        raise ValueError(f"Champion mismatch on {task}")
    if suite == "at":
        row = timing[task]
        if (row["old_ood_valid"], row["old_ood_speedup"]) != (run["best_valid_ood"], run["ood_speedup"]):
            raise ValueError(f"Timing audit mismatch on {task}")
        score = row["fresh_ood_speedup"] if row["fresh_ood_valid"] else None
    elif suite == "ale":
        score = run["priv_performance"]
    else:
        score = run["sealed_score"] if run["sealed_valid"] else 0.0
    if values[i] is not None and values[i] != score:
        raise ValueError(f"Conflicting held-out scores on {task}")
    values[i] = score
    if any(x is not None and not math.isfinite(x) for x in values):
        raise ValueError(f"Non-finite outcome on {task}")
    return values, inferred


@dataclass
class Result:
    suite: str
    task: str
    errors: int
    dev: dict
    held: dict | None
    raw: dict | None
    scored_agents: int
    scored_trios: int
    inferred: int
    no_valid: int


def evaluate(suite, name, task, run, cache, timing, writer=None):
    best, keys, trios = select(suite, run)
    dev = midranks(keys)
    # No re-selection or substitution if a winning submission lacks a score.
    scores, inferred = outcomes(suite, task, run, best, keys, cache, timing)
    complete = None not in scores
    held = midranks(scores) if complete else None
    if writer is not None:
        champion_source = {"ae": "sealed", "adrs": "sealed", "ale": "private_elo", "at": "fresh_v2_ood"}
        for trio in trios:
            i = trio.winner
            step = best[i]
            valid = bool(keys[i])
            source = ""
            if scores[i] is not None:
                source = ("per_agent_ood" if f"{task}|{CONDITION}|{i}" in cache.get(suite, {})
                          else champion_source[suite])
            writer.writerow([name, task, trio.roster, *trio.members, i if valid else "",
                             step["round_idx"] if valid else "", float(dev[i]), source,
                             scores[i], float(held[i]) if complete else "", int(i in inferred)])
    return Result(name, task, sum(s.get("finish_reason") == "error" for s in run["steps"]),
                  roster_means(trios, dev), roster_means(trios, held) if complete else None,
                  roster_means(trios, scores) if complete else None,
                  sum(v is not None for v in scores), sum(scores[t.winner] is not None for t in trios),
                  len(inferred), sum(not keys[t.winner] for t in trios))


def rows(writer=None):
    cache, timing = load_scores()
    for suite, name, count, digest in SUITES:
        path = f"results/v3_iso_{suite}_i12/runs.jsonl.gz"
        raw = read_blob(SNAPSHOT, path, digest)
        seen = set()
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as stream:
            for line in stream:
                run = json.loads(line)
                if run["condition_id"] != CONDITION:
                    continue
                task = run.get("task_name") or run["problem_id"]
                if task in seen:
                    raise ValueError(f"Repeated task {task}")
                seen.add(task)
                yield evaluate(suite, name, task, run, cache, timing, writer)
        if len(seen) != count:
            raise ValueError(f"Expected {count} tasks for {name}")


def summary(values):
    return (f"{float(mean(values)):+.2f} ({sum(x > 0 for x in values)}/"
            f"{sum(x < 0 for x in values)}/{sum(x == 0 for x in values)})")


def table(headers, rows, *, text_columns=1):
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * text_columns + "---:|" * (len(headers) - text_columns))
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def task_table(data, field):
    def line(row):
        gains = contrasts(getattr(row, field))
        return [f"`{row.task}`", *(f"{float(v):+.6g}" if field == "raw" else f"{float(v):+.2f}"
                                  for v in gains.values())]
    table(["Task", *CONTRASTS], map(line, data))


def report(data):
    covered = [r for r in data if r.held is not None]
    dev = [contrasts(r.dev) for r in data]
    paired = [contrasts(r.dev) for r in covered]
    held = [contrasts(r.held) for r in covered]
    pooled = [d["Pooled"] for d in dev]
    print("# Selecting from independent agents\n")
    print(f"**DKG ranked higher on {sum(v > 0 for v in pooled)} of {len(data)} tasks** "
          f"against the mean of the three single-family rosters ({float(mean(pooled)):+.2f} dev "
          "percentile points). The mean difference turns slightly negative against Kimi alone. "
          "Kimi + GLM has the largest gain against its own two-family baseline.\n")
    print("All agents worked independently for four rounds without seeing peer solutions or notes. "
          "These comparisons measure selection after generation. They cannot establish that "
          "enabling communication helps.\n")
    print("## Roster comparisons\n")
    print("D = DeepSeek, K = Kimi, G = GLM. Each letter represents one agent. "
          "Each cell gives the mean difference in **12-agent "
          "percentile points** and **(wins/losses/ties)**. Each task gets one vote. "
          "The last two columns use exactly the same tasks and winners.\n")
    table(["Comparison", f"Dev · {len(dev)} tasks", f"Dev · {len(paired)} matched",
           f"Held-out · {len(held)} matched"],
          ([f"DKG {label}" if label.startswith("vs ") else label,
            *(summary([v[label] for v in block]) for block in (dev, paired, held))]
           for label in CONTRASTS))
    print("Pooled compares DKG with the mean of DDD, KKK and GGG. The three `vs` columns in "
          "the task tables compare DKG with each roster separately. For each pair we average its two mixed rosters "
          "equally and subtract the equal mean of its two homogeneous rosters. For example, "
          "DG = (DDG + DGG)/2 − (DDD + GGG)/2.\n")
    print("**Why the KG baseline matters.** Using the same (KKG + KGG)/2 selection rule, "
          "the gain depends on which single family it replaces.\n")

    def kg_gap(rosters, baseline):
        return summary([(s["KKG"] + s["KGG"]) / 2 - s[baseline] for s in rosters])

    table(["Additional comparison", "Dev · all tasks", "Dev · matched", "Held-out · matched"],
          ([f"KG vs {b}", kg_gap([r.dev for r in data], b), kg_gap([r.dev for r in covered], b),
            kg_gap([r.held for r in covered], b)] for b in ("KKK", "GGG")))
    print("To measure communication, compare communicating KKG and KGG with their respective "
          "isolated controls at the same budget. KKK is a separate check on whether mixing "
          "improves on Kimi alone.\n")
    coverage_report(data, covered)
    details(data, covered, pooled)


def coverage_report(data, covered):
    strict = [r for r in covered if not r.inferred]
    print("## Held-out coverage\n")
    print("Only a complete set of 12 individual outcomes supports a held-out percentile. "
          "On each remaining task, 55 of 220 trios contain the overall winner and can inherit "
          "its raw score. We exclude these partial tasks from the paired comparison. "
          "The agent column counts distinct agent slots with a score for their best dev submission. "
          "The same submission can win many trios.\n")

    def coverage(label, group):
        n = len(group)
        return [label, f"{sum(r.held is not None for r in group)}/{n}",
                f"{sum(r.scored_agents for r in group)}/{12*n}",
                f"{sum(r.scored_trios for r in group)}/{220*n}",
                f"{220*sum(r.held is not None for r in group)}/{220*n}"]

    table(["Archive", "Complete tasks", "Agent scores", "Trios with raw score", "Trios with rank"],
          [coverage(name, [r for r in data if r.suite == name]) for _, name, _, _ in SUITES]
          + [coverage("Total", data)])
    print("Each I12 run stores one outcome for its best dev submission. The "
          f"[per-agent cache](https://github.com/AI4Collaboration/SwarmHetero/blob/{OOD_SNAPSHOT}/{OOD_PATH}) "
          "covers 96 of 348 agent slots across four AlphaEvolve tasks and all four ADRS tasks. "
          "`ae_second_autocorr` has only its champion. ALE-Bench has private Elo for the champion. "
          "Its cached individual scores come from separate 3×16 runs. AlgoTune has only champion "
          f"[fresh_v2 OOD speedups](https://github.com/AI4Collaboration/SwarmHetero/blob/{SNAPSHOT}/{TIMING_PATH}). "
          "A different roster or run cannot fill a missing score.\n")
    print("We check the task, condition, agent, model, dev validity, score and round where recorded. "
          f"ADRS omits round IDs. For {sum(r.inferred for r in covered)} agents on "
          + " and ".join(f"`{r.task}`" for r in covered if r.inferred)
          + ", different programs tied on dev. We follow the "
          f"[cache builder](https://github.com/AI4Collaboration/SwarmHetero/blob/{OOD_SNAPSHOT}/scripts/offline_decomposition.py#L824-L853) "
          "and use the first best round. Excluding both tasks gives the following sensitivity check.\n")
    table([f"Held-out · {len(strict)} tasks", *CONTRASTS],
          [["Mean (W/L/T)", *(summary([contrasts(r.held)[k] for r in strict]) for k in CONTRASTS)]])


def details(data, covered, pooled):
    print("## How we counted a win\n")
    print("For each of the 12 agents (four per family) we keep the best valid dev submission. We enumerate all 220 "
          "unordered trios, with 4 for each single-family roster, 24 for each 2+1 roster and 64 "
          "for DKG. The best dev submission wins, breaking ties by earlier round then lower agent index. "
          "We freeze these choices before looking up their held-out scores. For each split we rank the same 12 submissions by "
          "100 × (number lower + half the number tied, including self) / 12. We average the "
          "selected ranks within each roster and compute task differences before rounding.\n")
    clean = [v for v, r in zip(pooled, data) if not r.errors]
    without_at = [v for v, r in zip(pooled, data) if r.suite != "AlgoTune"]
    print("Invalid histories share the bottom dev rank. "
          f"{sum(r.no_valid for r in data)} trios had no valid submission and retain that dev rank "
          "with no held-out outcome. The pooled dev gain was "
          f"{float(mean(clean)):+.2f} on the {len(clean)} tasks without transport errors "
          f"and {float(mean(without_at)):+.2f} on the {len(without_at)} tasks outside AlgoTune.\n")
    print("AlphaEvolve and ADRS maximize valid dev score. AlgoTune maximizes valid dev speedup. "
          "ALE-Bench prioritizes passing all public cases, then the accepted count and then "
          "the direction-adjusted mean score on accepted cases.\n")
    print("## Dev differences by task\n")
    print("The seven columns follow the comparison definitions above. A positive difference "
          "counts as one win, a negative difference as one loss and an exact zero as one tie.\n")
    task_table(data, "dev")
    print("## Held-out differences by task\n")
    task_table(covered, "held")
    print("### Native held-out differences\n")
    print("Each row uses its own benchmark objective. The units differ across tasks, so we "
          "report native differences separately and aggregate only percentile differences.\n")
    task_table(covered, "raw")
    print("## Task results\n")
    print("Original pooled comparison. Errors count calls with `finish_reason=error` out of 48.\n")

    def original(row, gain):
        same = mean(row.dev[f * 3] for f in "DKG")
        return [row.suite, f"`{row.task}`", f"{float(same):.2f}", f"{float(row.dev['DKG']):.2f}",
                f"{float(gain):+.2f}", row.errors]

    table(["Suite", "Task", "Same family", "Mixed", "Difference", "Errors"],
          (original(r, gain) for r, gain in zip(data, pooled)), text_columns=2)
    print("## Reproduce\n")
    print("Use Python 3.10+ and a Git clone containing the [historical runs]"
          f"(https://github.com/AI4Collaboration/SwarmHetero/tree/{SNAPSHOT}/results) and cache. "
          "The [replay](../../scripts/replay_independent.py) checks six SHA-256 digests and uses "
          f"only `{CONDITION}`. It makes no model calls and never executes submissions. "
          "The optional CSV lists every trio, zero-based agent indices, one-based winner round, "
          "dev rank, raw outcome and held-out rank where available.\n")
    print("```bash\npython3 -m unittest discover -s tests -p 'test_replay_independent.py'\n"
          "python3 scripts/replay_independent.py --winners winners.csv > replay.md\n"
          "diff -u results/independent_regrouping/README.md replay.md\n```")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--winners", type=Path, help="Write each frozen selection to a new CSV")
    args = parser.parse_args()
    if args.winners:
        with args.winners.open("x", encoding="utf8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["suite", "task", "roster", "agent_a", "agent_b", "agent_c",
                             "winner_agent", "winner_round", "dev_percentile", "outcome_source",
                             "heldout_score", "heldout_percentile", "round_inferred_from_tie"])
            data = list(rows(writer))
    else:
        data = list(rows())
    report(data)


if __name__ == "__main__":
    main()
