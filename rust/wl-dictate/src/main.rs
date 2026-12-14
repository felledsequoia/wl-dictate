//! wl-dictate: one program for the tray, the dictation worker and the CLI
//! (port of `wl_dictate.py`; plan step 7 in `docs/rust-rewrite.md`).
//!
//! Every flag of the Python entry point is kept, with the same output and
//! exit codes. Tray (ksni + slint pill), worker, settings window and word-fix
//! dialog (slint) are all in this binary.

mod assets;
mod cfg;
mod check_models;
mod devices;
mod settings;
mod toggle;
mod tray;
mod worker;

use std::process::ExitCode;

use wldictate_core::pycompat::py_repr;

/// Printed by `--help` and after an unknown option.
const HELP: &str = "wl-dictate: realtime voice dictation for Wayland.

Usage:
    wl-dictate                        # tray app
    wl-dictate --worker               # dictation worker (spawned by the tray)
    wl-dictate --toggle               # toggle standard dictation via Unix socket
    wl-dictate --toggle-contextual    # toggle contextual (LLM) dictation
    wl-dictate --hold-start[-contextual] / --hold-stop  # push-to-talk
    wl-dictate --settings             # open the settings window
    wl-dictate --devices              # list input devices
    wl-dictate --check-models         # report which contextual models fit this machine
    wl-dictate --help                 # this text";

/// Exit code for a usage error (Python's `sys.exit(2)`).
const USAGE_ERROR: u8 = 2;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = args.first() else {
        return tray::main();
    };
    match first.as_str() {
        "--worker" => worker::main(),
        "--toggle" => toggle::main("toggle"),
        "--toggle-contextual" => toggle::main("toggle-contextual"),
        v @ ("--hold-start" | "--hold-start-contextual" | "--hold-stop") => {
            toggle::main(v.trim_start_matches('-'))
        }
        "--settings" => settings::main(),
        "--wordfix-dialog" => settings::wordfix_main(&args[1..]),
        "--check-models" => check_models::main(&args[1..]),
        "--devices" => devices::main(),
        "-h" | "--help" => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        other => {
            // Never fall through to the tray on a typo: that would start a
            // second tray next to the running one.
            eprintln!("wl-dictate: unknown option {}\n\n{HELP}", py_repr(other));
            ExitCode::from(USAGE_ERROR)
        }
    }
}
