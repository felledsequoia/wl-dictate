//! wl-dictate: one program for the tray, the dictation worker and the CLI
//! (port of `wl_dictate.py`; plan step 7 in `docs/rust-rewrite.md`).
//!
//! Every flag of the Python entry point is kept, with the same output and
//! exit codes. The tray is not ported yet and the worker runs live sessions only: until they are,
//! the Python program stays the one the service runs.

mod assets;
mod cfg;
mod check_models;
mod devices;
mod toggle;
mod tray;
mod worker;

use std::process::ExitCode;

use wldictate_core::pycompat::py_repr;

/// `wl_dictate.py`'s docstring, printed by `--help` and after an unknown
/// option.
const HELP: &str = "Unified entry point for wl-dictate.

Usage (source):
    python wl_dictate.py              # tray app
    python wl_dictate.py --worker     # dictation worker (spawned by the tray)
    python wl_dictate.py --toggle     # toggle standard dictation via Unix socket
    python wl_dictate.py --toggle-contextual  # toggle contextual (LLM) dictation
    python wl_dictate.py --hold-start[-contextual] / --hold-stop  # push-to-talk
    python wl_dictate.py --devices    # list input devices
    python wl_dictate.py --check-models  # report which contextual models fit this machine

    python wl_dictate.py --help       # this text

Usage (compiled binary):
    wl-dictate [--toggle|--toggle-contextual|--devices|--check-models|--help]";

/// Exit code for a usage error (Python's `sys.exit(2)`).
const USAGE_ERROR: u8 = 2;

fn not_ported(what: &str) -> ExitCode {
    eprintln!("wl-dictate: the {what} is not ported to Rust yet; run the Python program");
    ExitCode::from(USAGE_ERROR)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = args.first() else {
        return tray::main();
    };
    match first.as_str() {
        "--worker" => worker::main(),
        // Helper windows the tray spawns (built by the settings port).
        "--settings" => not_ported("settings window"),
        "--wordfix-dialog" => not_ported("word-fix dialog"),
        "--toggle" => toggle::main("toggle"),
        "--toggle-contextual" => toggle::main("toggle-contextual"),
        v @ ("--hold-start" | "--hold-start-contextual" | "--hold-stop") => {
            toggle::main(v.trim_start_matches('-'))
        }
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
