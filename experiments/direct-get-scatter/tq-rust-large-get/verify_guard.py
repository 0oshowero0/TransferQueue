"""Direct, non-networked assembly. Exercise both sides of the single scatter rule."""
from pathlib import Path
from itertools import accumulate
import numpy as np
import torch
from transfer_queue.storage.payload_transfer.direct_get import OutputColumn,DirectTensorDestination
from install_guard import switch
from range_sink import RangeSink
scope={}
exec(Path("compare.py").read_text().split("script = Path")[0],scope)
assembler=scope['add_rules']("guard")
rng=np.random.default_rng(6546)
checked=0
switch('guard')
for nt in [1,2]:
    torch.set_num_threads(nt)
    for n in [1023,1024,1025,32767,32768,32769,262144]:
        for rag in [True,False]:
            widths=[0,1,n,192,0,107,999,3] if rag else [n]*8
            schema={'dtype':torch.uint8}
            if rag:
                schema['per_sample_shapes']=[(i,) for i in widths]
            else:
                schema['shape']=(n,)
            ind=tuple(accumulate(widths,initial=0))
            gold=rng.integers(0,256,ind[-1],np.uint8)
            for chunk in [997,8193,32768,1024*1024]:
                for ro in [False,True]:
                    col=OutputColumn.allocate(schema,8,1)
                    assert col is not None
                    col.buffer.fill(66)
                    for positions in [(6,2,0,5),(7,4,1,3)]:
                        values=np.concatenate([gold[ind[i]:ind[i+1]] for i in positions])
                        h={'frames':[],'strided':[],'tensor_lists':[('x','uint8',[(widths[i],) for i in positions],len(values))]}
                        a=assembler(h,destinations={'x':DirectTensorDestination(col,positions)})
                        assert isinstance(a._spans[0][2],RangeSink) == (nt==1 or n<=32768)
                        buf=memoryview(bytes(values) if ro else values)
                        for j in range(0,len(values),chunk):
                            seg=buf[j:j+chunk]
                            a.consume_slice(seg,j,len(seg))
                    assert np.array_equal(col.buffer,gold)
                    checked+=1
switch('base')
print('verified',checked,'hybrid assembly cases')
