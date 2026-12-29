"""Generate a profiling binary with the original checked interface and alternate inner loops."""
from pathlib import Path
s = Path('original.rs').read_text()
s = s.replace('#[pyfunction]', '''
#[inline(always)]
unsafe fn blocks<const N: usize>(a: *const u8, b: *mut u8, n: usize) {
    let mut i=0;
    while n-i>=N {
        unsafe { std::ptr::copy_nonoverlapping(a.add(i),b.add(i),N) };
        i+=N;
    }
    if n>i {
        unsafe { std::ptr::copy_nonoverlapping(a.add(i),b.add(i),n-i) };
    }
}
#[pyfunction]
#[pyo3(signature = (src,dst,src_offsets,dst_offsets,lengths,mode=0))]''')
s = s.replace(') -> PyResult<()> {\n    if !src', '    mode: usize,\n) -> PyResult<()> {\n    if !src')
s = s.replace('unsafe { std::ptr::copy_nonoverlapping(from.add(a), to.add(b), n) };','''unsafe {
            let (x,y)=(from.add(a),to.add(b));
            match mode {
                0 => std::ptr::copy_nonoverlapping(x,y,n),
                1 => { std::hint::black_box((x,y,n)); },
                2 => {
                    for j in (0..n).step_by(4096) { y.add(j).write_volatile(*x.add(j)); }
                    std::ptr::copy_nonoverlapping(x,y,n)
                }
                3 => { for j in (0..n).step_by(4096) {
                    y.add(j).write_volatile(*x.add(j));
                    std::ptr::copy_nonoverlapping(x.add(j),y.add(j),4096.min(n-j));
                } }
                64 => blocks::<64>(x,y,n),
                128 => blocks::<128>(x,y,n),
                256 => blocks::<256>(x,y,n),
                512 => blocks::<512>(x,y,n),
                1024 => blocks::<1024>(x,y,n),
                2048 => blocks::<2048>(x,y,n),
                4096 => blocks::<4096>(x,y,n),
                4095 => {
                    let mut i=0;
                    while i < n {
                        let m = (4096 - ((y.addr()+i) & 4095)).min(n-i);
                        std::ptr::copy_nonoverlapping(x.add(i),y.add(i),m);
                        i+=m;
                    }
                }
                1023 => {
                    for i in (0..n).step_by(1024) {
                        std::ptr::copy_nonoverlapping(x.add(i),y.add(i),1024.min(n-i));
                    }
                }
                _ => unreachable!()
            }
        };''')
Path("numpy310/src/lib.rs").write_text(s)
