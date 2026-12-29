"""Override the allocator for the guarded candidate only. No files in TQ are edited."""
from transfer_queue.storage.payload_transfer import direct_get
import inspect
import textwrap

Col=direct_get.OutputColumn
base_alloc=Col.__dict__['allocate']
body=textwrap.dedent(inspect.getsource(Col.allocate))
body=body.replace("return cls((offsets[-1], *first[1:]), dtype, offsets)", """column = cls((offsets[-1], *first[1:]), dtype, offsets)
    column.longest = max(lengths,default=0)
    return column""")
assert 'column.longest' in body
ns=dict(vars(direct_get))
exec(body,ns)
def switch(name):
    Col.allocate=ns['allocate'] if name=='guard' else base_alloc
