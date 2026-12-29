//! Isolated cp310-abi3 NumPy-only adapter for the TQ CPU range-copy experiment.
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyMemoryView};

fn indices<'a>(x: &'a PyReadonlyArray1<'_, i64>) -> PyResult<&'a [i64]> {
    if !x.data().is_aligned() {
        return Err(PyValueError::new_err("expected aligned int64 indices"));
    }
    x.as_slice()
        .map_err(|_| PyValueError::new_err("expected 1-D contiguous indices"))
}

fn index(value: i64) -> PyResult<usize> {
    usize::try_from(value).map_err(|_| PyValueError::new_err("negative or oversized index"))
}

/// Synchronous copy. Caller keeps all inputs stable and owns each destination interval
/// exclusively until return. Other workers may write *different* intervals of the column.

#[inline(always)]
unsafe fn blocks<const N: usize>(a: *const u8, b: *mut u8, n: usize) {
    let mut i = 0;
    while n - i >= N {
        unsafe { std::ptr::copy_nonoverlapping(a.add(i), b.add(i), N) };
        i += N;
    }
    if n > i {
        unsafe { std::ptr::copy_nonoverlapping(a.add(i), b.add(i), n - i) };
    }
}
#[pyfunction]
#[pyo3(signature = (src,dst,src_offsets,dst_offsets,lengths,mode=0))]
fn copy_ranges(
    py: Python<'_>,
    src: &Bound<'_, PyArray1<u8>>,
    dst: &Bound<'_, PyArray1<u8>>,
    src_offsets: PyReadonlyArray1<'_, i64>,
    dst_offsets: PyReadonlyArray1<'_, i64>,
    lengths: PyReadonlyArray1<'_, i64>,
    mode: usize,
) -> PyResult<()> {
    if !src.is_c_contiguous() || !dst.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous byte buffers"));
    }
    // PyMemoryView_FromObject is available in the 3.10 stable ABI. Keep the exports
    // alive until after detach returns. The pointer comes from the typed NumPy array.
    let _source_export = PyMemoryView::from(src)?;
    let destination_export = PyMemoryView::from(dst)?;
    if destination_export.getattr("readonly")?.is_truthy()? {
        return Err(PyValueError::new_err("read-only destination"));
    }
    let (s, d, lens) = (
        indices(&src_offsets)?,
        indices(&dst_offsets)?,
        indices(&lengths)?,
    );
    if s.len() != d.len() || s.len() != lens.len() {
        return Err(PyValueError::new_err("inconsistent range counts"));
    }
    let (ns, nd) = (src.len(), dst.len());
    let (p, q) = (
        src.data().expose_provenance(),
        dst.data().expose_provenance(),
    );
    if ns != 0 && nd != 0 && p < q.saturating_add(nd) && q < p.saturating_add(ns) {
        return Err(PyValueError::new_err("aliased buffers"));
    }
    let mut spans = Vec::with_capacity(s.len());
    for i in 0..s.len() {
        let (a, b, n) = (index(s[i])?, index(d[i])?, index(lens[i])?);
        if a > ns || b > nd || n > ns - a || n > nd - b {
            return Err(PyValueError::new_err("range out of bounds"));
        }
        if n > 0 {
            spans.push((a, b, n));
        }
    }
    py.detach(|| {
        let from = std::ptr::with_exposed_provenance::<u8>(p);
        let to = std::ptr::with_exposed_provenance_mut::<u8>(q);
        for &(a, b, n) in &spans {
            // SAFETY: disjoint live buffers, prevalidated byte bounds and per-span
            // exclusive writes from the caller. Never borrow the whole dst mutably.
            unsafe {
                let (x, y) = (from.add(a), to.add(b));
                match mode {
                    0 => std::ptr::copy_nonoverlapping(x, y, n),
                    1 => {
                        std::hint::black_box((x, y, n));
                    }
                    2 => {
                        for j in (0..n).step_by(4096) {
                            y.add(j).write_volatile(*x.add(j));
                        }
                        std::ptr::copy_nonoverlapping(x, y, n)
                    }
                    3 => {
                        for j in (0..n).step_by(4096) {
                            y.add(j).write_volatile(*x.add(j));
                            std::ptr::copy_nonoverlapping(x.add(j), y.add(j), 4096.min(n - j));
                        }
                    }
                    64 => blocks::<64>(x, y, n),
                    128 => blocks::<128>(x, y, n),
                    256 => blocks::<256>(x, y, n),
                    512 => blocks::<512>(x, y, n),
                    1024 => blocks::<1024>(x, y, n),
                    2048 => blocks::<2048>(x, y, n),
                    4096 => blocks::<4096>(x, y, n),
                    4095 => {
                        let mut i = 0;
                        while i < n {
                            let m = (4096 - ((y.addr() + i) & 4095)).min(n - i);
                            std::ptr::copy_nonoverlapping(x.add(i), y.add(i), m);
                            i += m;
                        }
                    }
                    1023 => {
                        for i in (0..n).step_by(1024) {
                            std::ptr::copy_nonoverlapping(x.add(i), y.add(i), 1024.min(n - i));
                        }
                    }
                    _ => unreachable!(),
                }
            };
        }
    });
    Ok(())
}

#[pymodule]
fn copy_probe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(copy_ranges, m)?)
}
