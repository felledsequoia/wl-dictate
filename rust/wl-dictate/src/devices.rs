//! `--devices`: list input devices.

use std::process::ExitCode;

use wldictate_io::audio::list_inputs;

pub fn main() -> ExitCode {
    println!("Available input devices:");
    for (idx, name, sr) in list_inputs() {
        let sr = if sr > 0 { sr.to_string() } else { "??".into() };
        println!("  [{idx}] {name} -- {sr} Hz");
    }
    ExitCode::SUCCESS
}
