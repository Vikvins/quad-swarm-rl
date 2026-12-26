"""Recompute the paper tables from paired counts with Python 3.10+."""

from pathlib import Path
from collections import Counter
import csv, math


def load(f):
    return list(csv.DictReader((Path(__file__).parent / f).open(encoding="utf-8")))


def contrast(rows, ref):
    n = len(rows)
    agents = int(rows[0]["agents"])
    assert all(int(x["agents"]) == agents for x in rows)
    d = [int(r["guard"]) - int(r[ref]) for r in rows]
    sign = [sum(1 for v in d if (v > 0) - (v < 0) == k) for k in (1, 0, -1)]
    totals = [
        sum(int(r["guard"]) - int(r[ref]) for r in rows if r["layout"] == l)
        for l in sorted({r["layout"] for r in rows})
    ]
    m = len(totals)
    assert len(set(Counter(r["layout"] for r in rows).values())) == 1
    h = Counter({0: 1})
    for _ in totals:
        t = Counter()
        for a, count in h.items():
            for x in totals:
                t[a + x] += count
        h = t

    def quantile(p):
        cnt = math.ceil(p * m**m)
        for key, v in sorted(h.items()):
            cnt -= v
            if cnt <= 0:
                return 100 * key / (agents * n)

    return sign, [100 * sum(d) / (agents * n), quantile(0.025), quantile(0.975)]


main = load("paired.csv")
fresh = load("new-starts.csv")
stats = load("contrasts.csv")
assert len(main) == 240 and len(fresh) == 48
assert {a["seed"] for a in main}.isdisjoint({a["seed"] for a in fresh})
for data in main, fresh:
    assert len({(a["agents"], a["model"], a["layout"], a["seed"]) for a in data}) == len(data)
    scenes = {}
    for r in data:
        k = (r["agents"], r["layout"], r["seed"])
        assert scenes.setdefault(k, r["scene_sha"]) == r["scene_sha"]
for line in stats:
    group = main if line["group"] == "Guard panel" else fresh
    rows = [r for r in group if r["agents"] == line["agents"]]
    wtl, effect = contrast(rows, line["reference"])
    assert wtl == [int(line[i]) for i in ("wins", "ties", "losses")]
    assert all(
        abs(float(line[k]) - v) < 0.000051 for k, v in zip(("gain_pp", "lo_pp", "hi_pp"), effect)
    )
    print(line["group"], line["agents"], line["reference"], wtl, [round(v, 2) for v in effect])
for row in load("Guard-table.csv"):
    r = [
        x
        for x in main
        if x["agents"] == row["agents"] and row["adapter"] in ("All adapters", x["model"])
    ]
    assert len(r) == int(row["pairs"])
    for arm in ("base", "filter", "guard"):
        rate = 100 * sum(int(x[arm]) for x in r) / (len(r) * int(row["agents"]))
        assert abs(rate - float(row[arm])) < 0.000051
for row in load("contacts.csv"):
    r = [x for x in fresh if row["adapter"] in ("all", x["model"])]
    assert sum(int(x[row["setting"]]) for x in r) == int(row["safe"])
print("All checks passed.")
