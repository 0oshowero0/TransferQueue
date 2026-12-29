"""Single-thread, fixed addresses, same data, prebuilt indices & views. Fault time inside copy."""
import argparse
import csv
import gc
import mmap
import os
from pathlib import Path
import random
import resource
import statistics as st
import time
import numpy as np
import torch
from copy_probe import copy_ranges

cfg = argparse.ArgumentParser()
cfg.add_argument('--out', default='micro.csv')
cfg.add_argument('--modes', default='torch,rust,128,256,512,1024,dry')
cfg.add_argument('--kind', default='d,r')
cfg.add_argument('--rounds',type=int,default=9)
cfg.add_argument('--mib',type=int,default=128)
cfg.add_argument('--kib',type=int,default=256)
cfg.add_argument('--skew',type=int,default=0)
cfg.add_argument('--seed',type=int,default=123)
cfg.add_argument('--pages',default='fresh,warm')
args=cfg.parse_args()
torch.set_num_threads(1)
assert torch.get_num_threads()==1 and len(os.sched_getaffinity(0))==1
print('pid',os.getpid(),'core',os.sched_getaffinity(0),'torch',torch.__version__,torch.get_num_threads(),'glibc',os.confstr('CS_GNU_LIBC_VERSION'),os.getenv('GLIBC_TUNABLES'),flush=True)
def bench(kind,writer):
    nrows=args.mib*1024//args.kib
    assert nrows%16==0
    r=np.random.default_rng(4401)
    size=args.kib*1024
    widths=np.full(nrows,size,dtype=np.int64)
    if kind.startswith('r'):
        widths+=4*r.integers(-size//8,size//8+1,nrows)
    total = int(widths.sum())
    starts=widths.cumsum()-widths
    order=r.permutation(nrows)
    # Same source and destination virtual mappings across all timed calls.
    srcmap=mmap.mmap(-1,total+8192,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS)
    dstmap=mmap.mmap(-1,total+8192,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS)
    src=np.frombuffer(srcmap,dtype=np.uint8,count=total,offset=args.skew)
    dst=np.frombuffer(dstmap,dtype=np.uint8,count=total)
    src[:]=r.integers(0,256,total,dtype=np.uint8)
    dst_t=torch.from_numpy(dst)
    src_t=torch.from_numpy(src)
    rows=dst_t.split(widths.tolist())
    units=[]
    cursor=0
    for positions in np.split(order,16):
        lens=widths[positions]
        s=lens.cumsum()-lens+cursor
        d=starts[positions]
        count=int(lens.sum())
        tt=src_t[cursor:cursor+count]
        out=[rows[i] for i in positions]
        units.append((s,d,lens,tt,lens.tolist(),out))
        cursor+=count
    def run(name):
        if name=='torch':
            for _,_,_,t,sizes,views in units:
                torch.split_with_sizes_copy(t,sizes,dim=0,out=views)
        elif name=='torchrow':
            for _,_,_,t,sizes,views in units:
                for a,b in zip(t.split(sizes),views):
                    b.copy_(a)
        else:
            key={'rust':0,'dry':1,'touch':2,'page':3}.get(name,name)
            mode=int(key)
            for s,d,n,*_ in units:
                copy_ranges(src,dst,s,d,n,mode)
    modes=args.modes.split(',')
    configs=[(m,p) for p in args.pages.split(',') for m in modes if m!='dry' or p=='fresh']
    times={k:[] for k in configs}
    gc.collect()
    rng=random.Random(args.seed)
    for trial in range(-2,args.rounds):
        rng.shuffle(configs)
        for m,p in configs:
            dstmap.madvise(mmap.MADV_DONTNEED)
            if p=='warm':
                dst[::4096]=0
            if p=='hot':
                dst.fill(0)
            prev=resource.getrusage(resource.RUSAGE_THREAD)
            cpu=time.thread_time_ns()
            start=time.perf_counter_ns()
            run(m)
            elapsed=(time.perf_counter_ns()-start)/1e6
            cpu=(time.thread_time_ns()-cpu)/1e6
            post=resource.getrusage(resource.RUSAGE_THREAD)
            faults=post.ru_minflt-prev.ru_minflt
            if trial==-1 and m!='dry':
                for s,d,sizes,*_ in units:
                    for a,b,n in zip(s,d,sizes):
                        assert np.array_equal(src[a:a+n],dst[b:b+n]),m
            if trial>=0:
                times[m,p].append(elapsed)
                writer.writerow([kind,nrows,total,args.skew,p,m,trial,elapsed,cpu,faults,post.ru_nvcsw-prev.ru_nvcsw,post.ru_nivcsw-prev.ru_nivcsw,(post.ru_stime-prev.ru_stime)*1000])
    for p in args.pages.split(','):
        print(kind,p, ' '.join(f'{m}={st.median(times[m,p]):.3f}' for m in modes if (m,p) in times),flush=True)
with Path(args.out).open('w') as f:
    w=csv.writer(f)
    w.writerow('layout rows bytes skew pages mode round ms cpu_ms minflt nvcsw nivcsw sys_ms'.split())
    for k in args.kind.split(','):
        bench(k,w)
        f.flush()
