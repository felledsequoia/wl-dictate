//! wl-dictate pure logic. No I/O, no PyO3.

pub mod audio;
pub mod batch;
pub mod commands;
pub mod config;
pub mod coverage;
pub mod difflib;
pub mod handsfree;
pub mod ipc;
pub mod lexicon;
pub mod lexicon_live;
pub mod npcompat;
pub mod parakeet_words;
pub mod phonetic;
pub mod pycompat;
pub mod pyjson;
pub mod regions;
pub mod spm;
pub mod streaming;
pub mod textproc;
pub mod transform;
pub mod trimcut;
pub mod vad;
pub mod word;
pub mod wordfix;
pub mod wordfix_recent;
pub mod worker;
