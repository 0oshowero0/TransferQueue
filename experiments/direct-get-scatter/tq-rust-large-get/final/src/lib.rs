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
#[pyfunction]
fn copy_ranges(
    py: Python<'_>,
    src: &Bound<'_, PyArray1<u8>>,
    dst: &Bound<'_, PyArray1<u8>>,
    src_offsets: PyReadonlyArray1<'_, i64>,
    dst_offsets: PyReadonlyArray1<'_, i64>,
    lengths: PyReadonlyArray1<'_, i64>,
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
            // Keep copies short on first-write destinations. A long REP MOVSB can
            // be expensive when it faults repeatedly on freshly allocated pages.
            const BLOCK: usize = 1024;
            for i in (0..n).step_by(BLOCK) {
                unsafe {
                    std::ptr::copy_nonoverlapping(from.add(a + i), to.add(b + i), BLOCK.min(n - i));
                }
            }
        }
    });
    Ok(())
}

#[pymodule]
fn copy_block(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(copy_ranges, m)?)
}
