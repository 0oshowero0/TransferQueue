import csv,glob
from statistics import median
from pathlib import Path
for p in sorted(glob.glob('v-*.csv.audit.csv')):
    rows=list(csv.DictReader(open(p)))
    if not rows: continue
    print(p,rows[0]['worker_torch_threads_and_affinity'])
    keys='proc_ms proc_user proc_sys proc_minflt copy_ms copy_user copy_sys copy_minflt alloc_ms alloc_minflt main_user worker_cpu extra_cpu proc_nivcsw'.split()
    print('            ',' '.join(f'{k:>10}' for k in keys))
    for case in ['r256k','d256k']:
        for kind in ['base','rust']:
            subset=[r for r in rows if r['case']==case and r['kind']==kind]
            if not subset:continue
            print(case,kind,' '.join(f'{median(float(r[k]) for r in subset):10.3f}' for k in keys))
