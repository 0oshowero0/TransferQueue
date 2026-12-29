from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
import csv
for path in sorted(Path('.').glob('timeline_*.csv.timeline.csv')):
    d=defaultdict(list)
    for row in csv.DictReader(path.open()):
        d[(row['case'],row['kind'],row['round'])].append(row)
    table=defaultdict(list)
    out=csv.writer(open(path.name+'.by_round','w'))
    out.writerow('case kind trial ms start_ms avg_duration max_duration max_per_worker last_launch_ms tail_ms per_worker'.split())
    for (case,k,r),e in d.items():
        counts=Counter(x['tid'] for x in e)
        dur=[float(x['end_ms'])-float(x['start_ms']) for x in e]
        t=float(e[0]['elapsed_ms'])
        m=[t,min(float(x['start_ms']) for x in e),median(dur),max(dur),max(counts.values()),max(float(x['start_ms']) for x in e),t-max(float(x['end_ms']) for x in e)]
        out.writerow([case,k,r]+m+[str(sorted(counts.values()))])
        table[case,k].append(m)
    for (case,k),a in sorted(table.items()):
        print(path.stem,case,k,len(a),' '.join('%.2f'%median(v) for v in zip(*a)),{x:(sum(r[4]==x for r in a),round(median(r[0] for r in a if r[4]==x),2))for x in sorted(set(r[4] for r in a))})
