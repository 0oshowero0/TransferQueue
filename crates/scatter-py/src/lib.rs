// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyMemoryView};

/// Scatter one slice of a packed row stream into a shared output column.
/// The caller keeps both allocations stable and owns these output rows exclusively.
#[pyfunction]
fn scatter(
    py: Python<'_>,
    src: &Bound<'_, PyArray1<u8>>,
    dst: &Bound<'_, PyArray1<u8>>,
    row_ends: Vec<usize>,
    dst_offsets: Vec<usize>,
    stream_offset: usize,
) -> PyResult<()> {
    if !src.is_c_contiguous() || !dst.is_c_contiguous() {
        return Err(PyValueError::new_err("expected contiguous byte buffers"));
    }
    // Keep buffer exports alive across the GIL release, including read-only inline replies.
    let _src_view = PyMemoryView::from(src)?;
    let dst_view = PyMemoryView::from(dst)?;
    if dst_view.getattr("readonly")?.is_truthy()? {
        return Err(PyValueError::new_err("read-only destination"));
    }
    let (p, q) = (
        src.data().expose_provenance(),
        dst.data().expose_provenance(),
    );
    if !src.is_empty()
        && !dst.is_empty()
        && p < q.saturating_add(dst.len())
        && q < p.saturating_add(src.len())
    {
        return Err(PyValueError::new_err("source and destination overlap"));
    }

    // Validate the whole plan before writing any bytes.
    if row_ends.len() != dst_offsets.len() {
        return Err(PyValueError::new_err("inconsistent row counts"));
    }
    let mut start = 0;
    for (&end, &offset) in row_ends.iter().zip(&dst_offsets) {
        if end <= start || end - start > dst.len().saturating_sub(offset) {
            return Err(PyValueError::new_err("invalid row bounds"));
        }
        start = end;
    }
    if stream_offset > start || src.len() > start - stream_offset {
        return Err(PyValueError::new_err("slice exceeds row stream"));
    }
    let stop = stream_offset + src.len();
    py.detach(|| {
        let from = std::ptr::with_exposed_provenance::<u8>(p);
        let to = std::ptr::with_exposed_provenance_mut::<u8>(q);
        let mut start = 0;
        for (&end, &offset) in row_ends.iter().zip(&dst_offsets) {
            if start >= stop {
                break;
            }
            let lo = start.max(stream_offset);
            let hi = end.min(stop);
            // Bound long copies into fresh pages to avoid repeated mid-instruction
            // page faults in libc's large REP MOVSB path.
            const BLOCK: usize = 1024;
            for pos in (lo..hi).step_by(BLOCK) {
                // SAFETY: both ranges are in bounds and disjoint. Other workers
                // may write separate rows so never form a mutable slice of all dst.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        from.add(pos - stream_offset),
                        to.add(offset + (pos - start)),
                        BLOCK.min(hi - pos),
                    );
                }
            }
            start = end;
        }
    });
    Ok(())
}

#[pymodule]
fn _scatter(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scatter, m)?)
}
