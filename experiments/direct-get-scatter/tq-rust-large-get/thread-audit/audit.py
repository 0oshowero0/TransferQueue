"""Independent audit of archived TQ GET one-copy-worker replay; pass original replay.py arguments."""
import os,sys,threading,time,resource,contextlib,csv,inspect
from pathlib import Path
from transfer_queue.storage.payload_transfer.direct_get import OutputColumn
from variants import original, torch, np
import variants
ns=time.perf_counter_ns
def usage(thread=False):
    s=resource.getrusage(resource.RUSAGE_THREAD if thread else resource.RUSAGE_SELF)
    return ns(), s.ru_utime, s.ru_stime, s.ru_minflt, s.ru_nivcsw
def diff(b,a):
    return [(b[i]-a[i])*x for i,x in enumerate([1e-6,1e3,1e3,1,1])]
def oncores():
    result={}
    for p in Path('/proc/self/task').iterdir():
        try: result[int(p.name)] = int((p/'schedstat').read_text().split()[0])
        except FileNotFoundError: pass
    return result
class Trace:
    def __init__(self):
        self.worker_tids=set()
        self.wparams=set()
        self.dispatch=[]
        self.allocs=[]
    @contextlib.contextmanager
    def worker(self):
        self.worker_tids.add(threading.get_native_id())
        self.wparams.add((torch.get_num_threads(),tuple(sorted(os.sched_getaffinity(0)))))
        a=usage(True)
        yield
        self.dispatch.append(diff(usage(True),a))
    def start(self):
        self.dispatch.clear()
        self.allocs.clear()
        self.aff=tuple(sorted(os.sched_getaffinity(0)))
        self.t=oncores()
        self.ma=usage(True)
        self.a=usage()
    def end(self):
        d=diff(usage(),self.a)
        m=diff(usage(True),self.ma)
        ts=oncores()
        wrk=sum(ts[k]-self.t.get(k,0) for k in self.worker_tids)*1e-6
        others=[(ts[k]-self.t.get(k,0))*1e-6 for k in ts if k not in self.worker_tids and k!=threading.get_native_id()]
        self.result=d+m+np.sum(self.dispatch,axis=0).tolist()+np.sum(self.allocs,axis=0).tolist()+[wrk,sum(others),len(self.worker_tids), str(self.aff), str(self.wparams)]
    def log(self,case,k,r):
        self.writer.writerow([case,k,r]+self.result)
tr=Trace()
var0=variants.variant
def var(name):
    orig=var0(name)
    class Wrap(orig):
        def consume_slice(self,*a,**kw):
            with tr.worker(): return super().consume_slice(*a,**kw)
    return Wrap
variants.variant=var
mode=os.environ.get('MODE','fresh')
orig=OutputColumn.__post_init__
def init(self):
    a=usage(True)
    orig(self)
    if mode=="touch":
        self.buffer[::4096]=0
        self.buffer[-1]=0
    elif mode=="reuse":
        if not hasattr(tr,'buf') or len(tr.buf)!=len(self.buffer):
            tr.buf=self.buffer
            tr.buf.fill(0)
        self.buffer=tr.buf
    tr.allocs.append(diff(usage(True),a))
OutputColumn.__post_init__=init
# execute an instrumented copy of the replay, preserving all layout logic, validation and timing.
p=Path("replay.py")
s=p.read_text().replace('            start = time.perf_counter_ns()', '            tr.start()\n            start = time.perf_counter_ns()').replace('            gc1 = ', '            tr.end()\n            gc1 = ').replace('                times[k].append(dt)', '                tr.log(case, k, r)\n                times[k].append(dt)')
with open(sys.argv[sys.argv.index('--out')+1]+'.audit.csv','w') as fp:
    tr.writer=csv.writer(fp)
    tr.writer.writerow('case kind r'.split()+[q+'_'+w for q in ['proc','main','copy','alloc'] for w in ['ms','user','sys','minflt','nivcsw']]+'worker_cpu extra_cpu n_workers main_affinity worker_torch_threads_and_affinity'.split())
    exec(compile(s,'replay.py','exec'),{'__name__':'__main__','tr':tr})
