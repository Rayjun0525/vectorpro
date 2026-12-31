"""Paired sign tests and equal-budget curves from the saved evaluation rows."""
import json
from math import comb
from pathlib import Path
import sys

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/path_model")


def sign(a, b):
    """Two-sided exact sign test on problems solved by exactly one arm."""
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


report = {}
for split in ("test", "hard", "practical"):
    rows = json.loads((out / f"{split}.json").read_text())
    arms = {}
    for r in rows:
        arms.setdefault(r["arm"], {})[r["problem"]] = r
    won = {a: {i for i, r in rs.items() if r["program"]} for a, rs in arms.items()}
    report[split] = {
        "solved": {a: f"{len(w)}/{len(arms[a])}" for a, w in won.items()},
        "paired": {f"{g} vs {o}": {"only_first": len(won[g] - won[o]), "only_second": len(won[o] - won[g]),
                                   "p": sign(len(won[g] - won[o]), len(won[o] - won[g]))}
                   for g in won if g.startswith("goal") for o in won if not o.startswith("goal")},
        "solved_within_seconds": {a: {str(t): sum(bool(r["program"]) and r["seconds"] <= t for r in rs.values())
                                      for t in (.003, .01, .03, .1, .3, 1, 5)} for a, rs in arms.items()},
        "solved_within_candidates": {a: {str(n): sum(bool(r["program"]) and r["candidates"] <= n for r in rs.values())
                                         for n in (10, 100, 1000, 10000, 100000)} for a, rs in arms.items()},
        "shorter_than_generated": {a: sum(bool(r["program"]) and len(r["program"]) < r["length"] for r in rs.values())
                                   for a, rs in arms.items()},
        "held_out_or_kernel_failures": {a: sum(bool(r["program"]) and not (r["held_out"] and r["tensor_ok"])
                                               for r in rs.values()) for a, rs in arms.items()},
        "candidates_rejected_by_validation": {a: sum(r["rejected_by_validation"] for r in rs.values())
                                              for a, rs in arms.items()}}
(out / "summary.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
