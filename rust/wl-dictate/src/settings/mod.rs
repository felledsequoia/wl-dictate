//! The settings window and the word-fix dialog (slint), run as
//! `wl-dictate --settings` and `wl-dictate --wordfix-dialog [WORD...]`.
//!
//! Contract with the tray: it spawns this executable, waits for it to exit,
//! then reloads `config.json` itself (and restarts the worker when a
//! non-live path changed). Both processes edit and save the config file and
//! exit 0; stdout carries one JSON line per result (see `docs/rust-port-log.md`).

mod duration;
mod extras;
mod fields;
mod form;
mod keymap;
mod links;
mod model;
pub(crate) mod portal;
mod rawkeys;
mod save;
mod schema;
pub(crate) mod ui;
mod view;
mod wordfix;

use std::process::ExitCode;

/// `--settings`.
pub fn main() -> ExitCode {
    match ui::run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wl-dictate: settings window failed: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `--wordfix-dialog [WORD...]`.
pub fn wordfix_main(words: &[String]) -> ExitCode {
    wordfix::main(words)
}
