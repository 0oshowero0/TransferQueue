"""Summarize CPU GET medians and IQR; keep unfiltered data in each input CSV."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median,quantiles

with Path("summary.csv").open("w") as summary:
    w=csv.writer(summary)
    w.writerow("run case rows fields su bytes version calls p25_ms median_ms p75_ms speedup minflt_median gc2_total".split())
    for p in sorted(Path(".").glob("*.csv")):
        if p.name in ("summary.csv","micro.csv","micro2.csv") or p.name.endswith(".timeline.csv"):
            continue
        groups=defaultdict(lambda:defaultdict(list))
        for x in csv.DictReader(p.open()):
            groups[x["case"]][x["kind"]].append(x)
        for case,g in groups.items():
            ref=median(float(x["ms"]) for x in g["base"])
            for kind,a in g.items():
                x=a[0]
                assert sorted(int(v["round"]) for v in a)==list(range(len(g["base"])))
                q1,m,q3=quantiles([float(v["ms"]) for v in a],n=4,method="inclusive")
                w.writerow([p.stem,case,x["rows"],x["fields"],x["su"],x["bytes"],kind,len(a),q1,m,q3,ref/m,median(int(v["minflt"]) for v in a),sum(int(v["gc2"]) for v in a)])
            if p.stem in ["main_11","rev_11","results","timeline_separate","timeline_swapped"]:
                print(p.stem,case," ".join(f"{k}={median(float(x['ms']) for x in a):.2f}"for k,a in g.items()))
