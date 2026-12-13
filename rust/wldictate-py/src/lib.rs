//! Python bindings (`wldictate_native`). The only crate that depends on
//! PyO3: every function here is a thin wrapper over `wldictate-core` or
//! `wldictate-io`, so dropping Python later deletes this crate only.

use pyo3::prelude::*;

mod commands;
mod config;
mod lexicon;
mod notify;
mod phonetic;
mod textproc;
mod wordfix;

#[pymodule]
fn wldictate_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    commands::register(m)?;
    config::register(m)?;
    lexicon::register(m)?;
    notify::register(m)?;
    phonetic::register(m)?;
    textproc::register(m)?;
    wordfix::register(m)?;
    Ok(())
}
