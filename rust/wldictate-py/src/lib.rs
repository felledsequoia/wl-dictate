//! Python bindings (`wldictate_native`). The only crate that depends on
//! PyO3: every function here is a thin wrapper over `wldictate-core` or
//! `wldictate-io`, so dropping Python later deletes this crate only.

use pyo3::prelude::*;

mod addon_setup;
mod addons;
mod audio;
mod batch;
mod capture;
mod cloud;
mod commands;
mod config;
mod config_file;
mod convert;
mod emitter;
mod gpus;
mod handsfree;
mod hardware;
mod hypr;
mod ipc;
mod lexicon;
mod lexicon_live;
mod model_holder;
mod notify;
mod parakeet;
mod parakeet_cpp;
mod parakeet_words;
mod phonetic;
mod render;
mod single_instance;
mod streaming;
mod streaming_host;
mod textproc;
mod transform;
mod transform_backend;
mod transform_context;
mod transform_coordinator;
mod transform_session;
mod vad;
mod vkbd;
mod wordfix;
mod wordfix_recent;
mod worker;
mod worker_engine;
mod worker_run;
mod worker_session;

#[pymodule]
fn wldictate_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    audio::register(m)?;
    batch::register(m)?;
    capture::register(m)?;
    handsfree::register(m)?;
    gpus::register(m)?;
    cloud::register(m)?;
    addon_setup::register(m)?;
    addons::register(m)?;
    hardware::register(m)?;
    model_holder::register(m)?;
    parakeet::register(m)?;
    parakeet_cpp::register(m)?;
    parakeet_words::register(m)?;
    commands::register(m)?;
    config::register(m)?;
    config_file::register(m)?;
    lexicon::register(m)?;
    lexicon_live::register(m)?;
    notify::register(m)?;
    emitter::register(m)?;
    hypr::register(m)?;
    phonetic::register(m)?;
    render::register(m)?;
    vad::register(m)?;
    vkbd::register(m)?;
    streaming::register(m)?;
    textproc::register(m)?;
    wordfix::register(m)?;
    ipc::register(m)?;
    single_instance::register(m)?;
    transform::register(m)?;
    transform_backend::register(m)?;
    transform_context::register(m)?;
    transform_coordinator::register(m)?;
    transform_session::register(m)?;
    wordfix_recent::register(m)?;
    worker::register(m)?;
    worker_engine::register(m)?;
    worker_run::register(m)?;
    worker_session::register(m)?;
    Ok(())
}
