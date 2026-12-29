import csv
from collections import defaultdict
from statistics import median, quantiles

files = "sweep reverse jagged many put void width1 width2 gib".split()
total = 0
with open("summary.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        "run case rows fields su bytes inline_sus regular_spans scatter_spans kind rounds p25_ms median_ms p75_ms main_over_candidate full_gc_median full_gc_total minor_faults_median".split()
    )
    for file in files:
        groups = defaultdict(lambda: defaultdict(list))
        for r in csv.DictReader(open(file + ".csv")):
            groups[r["case"]][r["kind"]].append(r)
            total += 1
        for case, table in groups.items():
            base = median(float(r["ms"]) for r in table["base"])
            for kind, rs in table.items():
                r = rs[0]
                times = [float(t["ms"]) for t in rs]
                q = quantiles(times, n=4, method="inclusive")
                gcs = [int(t["gc2"]) for t in rs]
                assert [int(x["round"]) for x in rs] == list(range(len(times)))
                assert (
                    len(times) == len(table["base"])
                    and r["bytes"] == table["base"][0]["bytes"]
                )
                w.writerow(
                    [
                        file,
                        case,
                        *[
                            r[f]
                            for f in "rows fields su bytes inline_sus regular_spans scatter_spans".split()
                        ],
                        kind,
                        len(times),
                        *q,
                        base / q[1],
                        median(gcs),
                        sum(gcs),
                        median(int(t["minflt"]) for t in rs),
                    ]
                )
print(total, "measured Manager calls")
