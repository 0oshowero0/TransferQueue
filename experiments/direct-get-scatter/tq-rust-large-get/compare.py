"""Layer a minimal per-column rule over the same benchmark; no edits to TQ."""
from pathlib import Path
import inspect
import variants
from variants import original, RangeSink, into_ranges

def dispatch(target,*args):
    if isinstance(target,RangeSink):
        into_ranges(target,*args)
    else:
        original._copy_into_scatter_u8(target,*args)

def add_rules(kind):
    if kind not in ("hybrid","maximum","guard"):
        return unmodified(kind)
    ns={**vars(original), "RangeSink":RangeSink, "_copy_into_scatter_u8":dispatch}
    s=inspect.getsource(original._bind_destination_rows)
    pick="column.buffer.nbytes <= num_rows * 32768"
    if kind=="guard":
        pick="(1 if offsets is None else column.longest) * unit_bytes <= 32768"
    if kind=="maximum":
        s=s.replace("    if offsets is None:\n        if any(shape", "    widest = 0\n    if offsets is None:\n        widest = unit_bytes\n        if any(shape")
        s=s.replace("            total += length * unit_bytes", "            widest = max(widest,length * unit_bytes)\n            total += length * unit_bytes")
        pick="widest <= 32768"
    s=s.replace("    views = column.byte_rows()", f'''    if {pick} or torch.get_num_threads() == 1:
        return RangeSink("block", column, positions, unit_bytes)
    views = column.byte_rows()''')
    assert 'return RangeSink' in s
    exec(s,ns)
    src = inspect.getsource(original.PayloadAssembler).replace('isinstance(target, _ScatterSpan)', 'isinstance(target, (_ScatterSpan, RangeSink))')
    exec(src,ns)
    return ns["PayloadAssembler"]

unmodified=variants.variant
variants.variant=add_rules
script = Path("replay.py").read_text()
script = script.replace('    "inline": (512','''    "mix":(4096,1,2,1024,4,"rand"),
    "mix16":(4096,1,16,1024,4,"rand"),
    "mixmid":(4096,1,2,1024,4,"rand"),
    "thin":(8192,1,2,1024,4,"rand"),
    "mid2":(8192,1,2,16384,4,"rand"),
    "edge2":(4096,1,2,32768,4,"rand"),
    "wide2":(2048,1,2,65536,4,"rand"),
    "inline": (512''')
script=script.replace('    tail = (unit', '''    if case in ("mix","mix16","mixmid","thin"):
        # Ragged outliers placed uniformly by batch position.
        every,width = {"mix":(32,896*1024),"mix16":(32,896*1024),"mixmid":(4,112*1024),"thin":(128,65536)}[case]
        for i in range(0,n,every):
            lens[i]=width//4
    tail = (unit''')
script=script.replace('counts = [0, 0]', 'counts = [0, 0]; routes = {}')
script=script.replace('counts[int(not isinstance(t, torch.Tensor))] += 1','''counts[int(not isinstance(t, torch.Tensor))] += 1
                    routes.setdefault(kind,[]).append(type(t).__name__)'''.replace('kind,','k,'))
script=script.replace('    check = False','''    print('routes',case,{key:{cls:items.count(cls) for cls in set(items)} for key,items in routes.items()},flush=True)
    check = False''')
from install_guard import switch  # noqa: E402
script=script.replace("        counts[:] = [0, 0]", "        switch(k)\n        counts[:] = [0, 0]")
script=script.replace("            assembler = variants[k]", "            switch(k)\n            assembler = variants[k]")
script=script.replace("    del mgr._get_from_single_storage_unit", "    switch('base')\n    del mgr._get_from_single_storage_unit")
exec(compile(script,'replay.py','exec'),{'__name__':'__main__','switch':switch})
