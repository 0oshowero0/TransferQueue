"""Keep process medians separate, never compare across processes."""

import statistics as st
import csv
from collections import defaultdict

with open("summary.csv", "w") as fp:
    w = csv.writer(fp)
    w.writerow(
        "run case method unit rounds median p25 p75 ratio full_gc_total no_gc_median".split()
    )
    for key in ["runs", "reverse", "mpi", "mpi1", "gather", "gather_mpi"]:
        io = key.startswith("gather")
        values = defaultdict(list)
        for r in csv.DictReader(open(key + ".csv")):
            case = r["ranges"] + "x" + r["mean_width"] if io else r["case"]
            values[case, r["kind"]].append(
                (float(r["us" if io else "ms"]), int(r["gc2"]) if not io else 0)
            )
        for (case, k), pairs in values.items():
            base = st.median(x for x, g in values[case, "base"])
            q = st.quantiles([x for x, g in pairs], n=4, method="inclusive")
            gc = [g for x, g in pairs]
            nl = [x for x, g in pairs if not g]
            w.writerow(
                [
                    key,
                    case,
                    k,
                    "us" if io else "ms",
                    len(pairs),
                    q[1],
                    q[0],
                    q[2],
                    base / q[1],
                    sum(gc) if not io else "",
                    st.median(nl) if not io and nl else "",
                ]
            )
