//! Lab-only synchronous byte scatter/gather. Never retains a pointer after return.
use pyo3::buffer::{PyBuffer, ReadOnlyCell};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn indices<'a>(py: Python<'a>, b: &'a PyBuffer<i64>) -> PyResult<&'a [ReadOnlyCell<i64>]> {
    b.as_slice(py)
        .filter(|_| b.dimensions() == 1 && matches!(b.format().to_bytes(), b"l" | b"q"))
        .ok_or_else(|| PyValueError::new_err("expected 1-D contiguous native int64 indices"))
}

fn index(n: i64) -> PyResult<usize> {
    usize::try_from(n).map_err(|_| PyValueError::new_err("negative or oversized index"))
}

/// Copy selected disjoint ranges between two distinct byte buffers.
/// Caller owns the written ranges exclusively and keeps all inputs stable until return.
#[pyfunction]
fn copy_ranges(
    py: Python<'_>,
    src: PyBuffer<u8>,
    dst: PyBuffer<u8>,
    src_offsets: PyBuffer<i64>,
    dst_offsets: PyBuffer<i64>,
    lengths: PyBuffer<i64>,
) -> PyResult<()> {
    if dst.readonly() {
        return Err(PyValueError::new_err("read-only destination"));
    }
    if [&src, &dst]
        .iter()
        .any(|b| b.dimensions() != 1 || !b.is_c_contiguous())
    {
        return Err(PyValueError::new_err(
            "expected 1-D contiguous byte buffers",
        ));
    }
    let (s, d, lens) = (
        indices(py, &src_offsets)?,
        indices(py, &dst_offsets)?,
        indices(py, &lengths)?,
    );
    if s.len() != d.len() || s.len() != lens.len() {
        return Err(PyValueError::new_err("inconsistent range counts"));
    }
    let (ns, nd) = (src.item_count(), dst.item_count());
    let (p, q) = (src.buf_ptr().addr(), dst.buf_ptr().addr());
    if ns != 0 && nd != 0 && p < q.saturating_add(nd) && q < p.saturating_add(ns) {
        return Err(PyValueError::new_err("aliased buffers"));
    }

    // Snapshot validated offsets before detaching so the copy never rereads Python indices.
    let mut spans = Vec::with_capacity(s.len());
    for i in 0..s.len() {
        let (a, b, n) = (
            index(s[i].get())?,
            index(d[i].get())?,
            index(lens[i].get())?,
        );
        if a > ns || b > nd || n > ns - a || n > nd - b {
            return Err(PyValueError::new_err("range out of bounds"));
        }
        if n > 0 {
            spans.push((a, b, n));
        }
    }

    py.detach(|| {
        let from = src.buf_ptr().cast::<u8>();
        let to = dst.buf_ptr().cast::<u8>();
        for &(a, b, n) in &spans {
            // SAFETY: both exports are held, bounds and aliasing checked above. External
            // synchronization is per range. Do not take an exclusive slice of the whole column.
            unsafe { std::ptr::copy_nonoverlapping(from.add(a), to.add(b), n) };
        }
    });
    Ok(())
}

#[pymodule]
fn tq_ranges(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(copy_ranges, m)?)
}
