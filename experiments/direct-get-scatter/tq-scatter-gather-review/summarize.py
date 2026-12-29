import csv
from collections import defaultdict
from statistics import median, quantiles
from pathlib import Path

with open("summary.csv", "w") as fp:
    out = csv.writer(fp)
    out.writerow(
        "run case rows fields su bytes kind unit rounds p25 median p75 base_over_candidate full_gc_total non_gc_median".split()
    )
    for key in [
        "forward",
        "reverse",
        "one",
        "thr-1-2",
        "thr-1-1",
        "thr-8-1",
        "thr-8-2",
        "put",
        "repeat_put",
    ]:
        if not Path(key + ".csv").exists():
            continue
        put = key.endswith("put")
        unit = "us" if put else "ms"
        groups = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(key + ".csv")):
            case = r["ranges"] + "x" + r["mean_bytes"] if put else r["case"]
            groups[case][r["kind"]].append(r)
        for case, values in groups.items():
            baseline = median(float(r[unit]) for r in values["base"])
            parts = []
            for kind, rows in values.items():
                times = [float(r[unit]) for r in rows]
                assert len(times) == len(values["base"])
                p25, med, p75 = quantiles(times, n=4, method="inclusive")
                gc = sum(int(r["gc2"]) for r in rows) if not put else ""
                clean = [float(r["ms"]) for r in rows if not put and int(r["gc2"]) == 0]
                r = rows[0]
                out.writerow(
                    [
                        key,
                        case,
                        r.get("rows", r.get("ranges")),
                        r.get("fields", 1),
                        r.get("su", ""),
                        r["bytes"],
                        kind,
                        unit,
                        len(rows),
                        p25,
                        med,
                        p75,
                        baseline / med,
                        gc,
                        median(clean) if clean else "",
                    ]
                )
                parts.append(f"{kind} {med:.2f} [{baseline / med:.2f}x] GC{gc}")
            print(key, case, " ".join(parts))
