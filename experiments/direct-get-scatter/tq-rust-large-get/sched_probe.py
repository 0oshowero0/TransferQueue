"""Instrument the per-worker window timeline, including an A/A control."""
from pathlib import Path
import sys
import csv
import time  # noqa: F401 - used in instrumented closure
import threading  # noqa: F401 - used in instrumented closure

events=[]
source=Path("compare.py").read_text()
source=source.replace("variants.variant=add_rules",'''def audited(k):
    real = add_rules("base" if k=="control" else k)
    class Monitor(real):
        def consume_slice(self,*args):
            t=time.perf_counter_ns()
            try:
                return super().consume_slice(*args)
            finally:
                events.append((threading.get_native_id(),t,time.perf_counter_ns()))
    return Monitor
variants.variant=audited''')
source=source.replace("exec(compile(script,",'''script=script.replace("            start = time.perf_counter_ns()", "            events.clear()\\n            start = time.perf_counter_ns()")
script=script.replace("                times[k].append(dt)", "                trace.writerows((case,r,k,dt,tid,(a-start)/1e6,(b-start)/1e6) for tid,a,b in events)\\n                times[k].append(dt)")
exec(compile(script,''').replace("'switch':switch","'switch':switch,'events':events,'trace':trace")
with open(sys.argv[sys.argv.index("--out")+1]+".timeline.csv","w") as f:
    trace=csv.writer(f)
    trace.writerow("case round kind elapsed_ms tid start_ms end_ms".split())
    exec(compile(source,"compare.py","exec"))
