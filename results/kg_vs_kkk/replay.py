"""Check archived receipts and recompute paired task margins without API calls."""

import csv
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def margins(teams, scores):
    tasks = defaultdict(dict)
    for rid, score in scores.items():
        t = teams[rid]
        tasks[t["task"]][t["mode"], t["arm"]] = Fraction(score)

    for task, values in tasks.items():
        check(len(values) == 8, f"Incomplete task {task}")
        scale = Fraction(100) / (max(values.values()) or 1)

        def side(mode, kind):
            return scale * mean(values[mode, p + "_" + kind] for p in "AB")

        shared = side("shared", "mix") - side("shared", "ref")
        independent = side("independent", "mix") - side("independent", "ref")
        yield task, (shared, independent, shared - independent)


def report(label, scores):
    print(label, len(scores), "tasks")
    for i, metric in enumerate("SIJ"):
        v = [values[i] for values in scores.values()]
        wins = sum(x > 0 for x in v)
        losses = sum(x < 0 for x in v)
        reduced = [x[i] for task, x in scores.items() if task != "ae_uncertainty_hermite"]
        print(f"{metric} mean {float(mean(v)):+.4f} median {float(median(v)):+.4f} "
              f"W/L/T {wins}/{losses}/{len(v)-wins-losses} "
              f"excluding Hermite {float(mean(reduced)):+.4f}")


def main():
    data = rows("results")
    teams = {t["run_id"]: t for t in data}
    check(len(teams) == len(data) == 64, "Expected 64 unique teams")
    check(set(teams) == {r["run_id"] for r in rows("schedule")}, "Schedule mismatch")
    charges, counts, truncated = Counter(), Counter(), Counter()
    for row in rows("calls"):
        rid = row["run_id"]
        charges[rid] += Decimal(row["usd"])
        if row["finish"] != "error":
            counts[rid] += 1
            truncated[rid] += int(row["finish"] == "length")
    check(set(charges) == set(teams), "Receipt mismatch")
    for rid, t in teams.items():
        check(charges[rid] == Decimal(t["usd"]), f"Cost mismatch {rid}")
        check(counts[rid] == 3 * int(t["rounds"]), f"Seat count mismatch {rid}")
        check(truncated[rid] == int(t["length"]), f"Truncation mismatch {rid}")
    print("Itemized USD", sum(charges.values()))
    for mode in ("shared", "independent"):
        totals, rates = [], []
        for kind in ("mix", "ref"):
            ids = [k for k, t in teams.items() if t["mode"] == mode and t["arm"].endswith(kind)]
            totals.append(sum(charges[k] for k in ids))
            rates.append(sum(truncated[k] for k in ids) / sum(counts[k] for k in ids))
        gap = abs(totals[0] - totals[1]) / min(totals)
        print(f"{mode} KG/KKK USD {totals[0]:.4f}/{totals[1]:.4f} gap {gap:.3%} "
              f"truncated {rates[0]:.2%}/{rates[1]:.2%}")

    full = dict(margins(teams, {k: t["ood"] for k, t in teams.items()}))
    expected = {t["task"]: t for t in rows("effects")}
    check(len(full) == 8 and full.keys() == expected.keys(), "Task set mismatch")
    for task, values in full.items():
        for metric, value in zip("SIJ", values):
            check(abs(float(value) - float(expected[task][metric])) < 1e-10, task)
    report("Final", full)
    for cap in ("1.50", "1.75", "2.00"):
        subset = [t for t in rows("caps") if t["cap_usd"] == cap]
        scores = {t["run_id"]: t["ood"] for t in subset}
        check(scores.keys() == teams.keys() and len(subset) == 64, "Cap coverage")
        same = sum(t["winner"] == teams[t["run_id"]]["winner"] for t in subset)
        report(f"USD {cap}, {same} unchanged,", dict(margins(teams, scores)))
    early = {k: t["ood4"] for k, t in teams.items() if t["has_r4"] == "1"}
    report("Round four", dict(margins(teams, early)))


if __name__ == "__main__":
    main()
