"""Apply the manual review to the sets drawn by build_sets.py.

Usage: python apply_review.py DRAFT_DIR DECISIONS_CSV OUT_DIR

Each decision keeps a doubtful row or swaps it for a reserve row of the same
intent. Swapped-out rows are discarded, not returned to the reserve.
"""
import collections
import csv
import sys
from pathlib import Path


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(draft, decisions, out):
    draft, out = Path(draft), Path(out)
    sets = {n: read(draft / f"{n}.csv") for n in ("evolution", "validation", "reserve", "test")}
    reserve = {r["source_row"]: r for r in sets["reserve"]}
    swaps = {d["source_row"]: d["replacement_row"]
             for d in read(decisions) if d["decision"] == "swap"}
    assert len(set(swaps.values())) == len(swaps), "replacement used twice"
    done = 0
    for name in ("evolution", "validation"):
        for i, r in enumerate(sets[name]):
            if r["source_row"] in swaps:
                new = reserve.pop(swaps[r["source_row"]])
                assert new["intent"] == r["intent"], (r, new)
                sets[name][i] = new
                done += 1
        assert set(collections.Counter(r["intent"] for r in sets[name]).values()) == {10}
    assert done == len(swaps)
    sets["reserve"] = list(reserve.values())
    for name, rows in sets.items():
        with open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
