use pyo3::prelude::*;

/// Calls `f` on a new stack, below the address `start` if one of the first `attempts` lies there.
fn on_lower_stack(start: usize, attempts: usize, f: fn()) {
    let position = 0u8;
    if (&raw const position as usize) < start || attempts == 0 {
        f()
    } else {
        // The stacks above stay in use, so the next one lies elsewhere.
        stacker::grow(8 << 20, || on_lower_stack(start, attempts - 1, f))
    }
}

/// Drops a new object of `class_` on a thread that Python does not know, and attaches that thread to
/// Python on another stack.
#[pyfunction]
pub fn _drop_on_new_stack_for_testing(py: Python<'_>, class_: &Bound<'_, PyAny>) -> PyResult<()> {
    // Made here, as a caller would keep a reference to it.
    let object = class_.call0()?.unbind();
    py.detach(|| {
        std::thread::spawn(|| {
            // The thread is not attached, so PyO3 destroys it at the next attach.
            drop(object);
            let position = 0u8;
            // Lower than all of this thread's own stack.
            let start = (&raw const position as usize).saturating_sub(4 << 20);
            on_lower_stack(start, 4, || polars_utils::python_stack::attach(|_| ()));
        })
        .join()
        .unwrap()
    });
    Ok(())
}
