//! specaudit_rs: optional Rust speed-ups for specaudit.
//!
//! Python is the reference implementation of everything here (concepts_brief.md,
//! ADR-0007). Import this module only through `specaudit._native`, which checks that
//! the build is fresh and reports which backend ran.
use pyo3::prelude::*;

mod ngram;

#[pymodule]
fn specaudit_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SOURCE_HASH", env!("SPECAUDIT_SOURCE_HASH"))?;
    m.add_class::<ngram::NgramIndex>()?;
    m.add_function(wrap_pyfunction!(ngram::lookup_plan, m)?)?;
    Ok(())
}
