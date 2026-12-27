//! wl-dictate engines (plan: docs/rust-rewrite.md): GPU detection, add-on
//! downloads, cloud and local ASR back-ends. No PyO3 here.

pub mod addon_setup;
pub mod addons;
pub mod cloud;
pub mod gpus;
pub mod hardware;
pub mod hf;
pub mod http;
pub mod kws_model;
pub mod model_holder;
pub mod parakeet;
pub mod parakeet_cpp;
pub mod parakeet_models;
pub mod sse;
pub mod update;
pub mod whisper_addon;
pub mod whisper_align;
pub mod whisper_cpp;
