//! Routing of finalized utterances (`_handle_final`, `_finish_voice_stop`,
//! `_execute_voice_command` in `wldictate/worker.py`).

use crate::commands::{match_command, strip_literal};
use crate::handsfree::{normalize_phrase, strip_trailing_phrase};
use crate::pycompat::strip;

/// The emitter, formatter and (contextual mode) transform coordinator of a
/// session. Every call may fail with the host's error, propagated as is.
pub trait Screen {
    type Err;
    /// The emitter edits text in place (`CorrectingEmitter`); commit-mode
    /// text, once typed, stays.
    fn correcting(&self) -> bool;
    fn sync(&mut self, text: &str) -> Result<(), Self::Err>;
    fn merge_previous(&mut self) -> Result<(), Self::Err>;
    fn press_key(&mut self, key: &str) -> Result<(), Self::Err>;
    fn reset_regions(&mut self) -> Result<(), Self::Err>;
    fn set_clipboard(&mut self, text: &str) -> Result<(), Self::Err>;
    /// `emitter.previous_logical`.
    fn previous_logical(&mut self) -> Result<String, Self::Err>;
    /// `formatter.reseed(text)`.
    fn reseed(&mut self, text: &str) -> Result<(), Self::Err>;
    /// A transform coordinator is present (contextual mode).
    fn has_coordinator(&self) -> bool;
    /// `coordinator.submit(text, merge_all=merge_all)`.
    fn submit(&mut self, text: &str, merge_all: bool) -> Result<(), Self::Err>;
}

/// Route a finalized utterance: voice command, verbatim escape, or
/// contextual transform (in that priority order). Returns true when the
/// utterance was the stop phrase (the caller ends the session).
pub fn handle_final<S: Screen>(
    s: &mut S,
    final_: Option<&str>,
    merge_all: bool,
    stop_phrase: &str,
) -> Result<bool, S::Err> {
    let Some(final_) = final_.filter(|f| !f.is_empty()) else {
        return Ok(false);
    };
    let correcting = s.correcting();
    if !merge_all {
        // A rollover chain is one long message, never a command.
        if !stop_phrase.is_empty() && normalize_phrase(final_) == normalize_phrase(stop_phrase) {
            if correcting {
                s.sync("")?; // the spoken command never stays on screen
                s.reseed("")?;
            }
            return Ok(true);
        }
        if let Some(command) = match_command(final_)
            && correcting
        {
            execute_voice_command(s, command)?;
            return Ok(false);
        }
        if let Some(literal) = correcting.then(|| strip_literal(final_)).flatten() {
            // "literally ..."; type verbatim: remove the guard word from the
            // screen and never send this utterance to the LLM.
            s.sync(&literal)?;
            s.reseed(&literal)?;
            return Ok(false);
        }
    }
    if s.has_coordinator() {
        s.submit(final_, merge_all)?;
    }
    Ok(false)
}

/// The keyword spotter heard the stop phrase at the end of `final_`: erase
/// the phrase from the screen and route whatever preceded it. Returns true
/// when the phrase was erased.
pub fn finish_voice_stop<S: Screen>(
    s: &mut S,
    final_: Option<&str>,
    phrase: &str,
    merge_all: bool,
) -> Result<bool, S::Err> {
    let Some(final_) = final_.filter(|f| !f.is_empty()) else {
        return Ok(false);
    };
    let Some(rest) = strip_trailing_phrase(final_, phrase) else {
        // Trailing words don't resemble the phrase: keep them.
        handle_final(s, Some(final_), merge_all, "")?;
        return Ok(false);
    };
    if !s.correcting() {
        return Ok(false); // commit mode: the text is already typed and stays
    }
    if s.has_coordinator() && !strip(&rest).is_empty() {
        s.submit(&rest, merge_all)?;
        return Ok(true);
    }
    s.sync(&rest)?;
    s.reseed(&rest)?;
    Ok(true)
}

/// Run one LLM-free edit command. The spoken command itself is on screen
/// (live-typed) as the current utterance region and is always removed.
pub fn execute_voice_command<S: Screen>(s: &mut S, action: &str) -> Result<(), S::Err> {
    match action {
        "scratch" => {
            s.merge_previous()?; // reach back over the previous utterance too
            s.sync("")?;
            s.reseed("")
        }
        "newline" => {
            s.sync("\n")?; // command text replaced by a line break
            s.reseed("")
        }
        // Return typically submits (chat send) and Tab may move focus: the
        // text is no longer ours, so screen ownership is reset.
        "enter" | "tab" | "escape" => {
            s.sync("")?; // remove the command text first
            let key = match action {
                "enter" => "Return",
                "tab" => "Tab",
                _ => "Escape",
            };
            s.press_key(key)?;
            s.reset_regions()?;
            s.reseed("")
        }
        "copy" => {
            // Copy the previous utterance to the clipboard; remove the
            // spoken command; the text itself stays on screen.
            s.sync("")?;
            let prev = s.previous_logical()?;
            let text = strip(&prev);
            if !text.is_empty() {
                s.set_clipboard(text)?;
            }
            let prev = s.previous_logical()?;
            s.reseed(&prev)
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[derive(Default)]
    struct Log {
        correcting: bool,
        coordinator: bool,
        calls: Vec<String>,
    }

    impl Screen for Log {
        type Err = Infallible;
        fn correcting(&self) -> bool {
            self.correcting
        }
        fn sync(&mut self, t: &str) -> Result<(), Infallible> {
            self.calls.push(format!("sync {t:?}"));
            Ok(())
        }
        fn merge_previous(&mut self) -> Result<(), Infallible> {
            self.calls.push("merge_previous".into());
            Ok(())
        }
        fn press_key(&mut self, k: &str) -> Result<(), Infallible> {
            self.calls.push(format!("key {k}"));
            Ok(())
        }
        fn reset_regions(&mut self) -> Result<(), Infallible> {
            self.calls.push("reset".into());
            Ok(())
        }
        fn set_clipboard(&mut self, t: &str) -> Result<(), Infallible> {
            self.calls.push(format!("clip {t:?}"));
            Ok(())
        }
        fn previous_logical(&mut self) -> Result<String, Infallible> {
            Ok(" prev. ".into())
        }
        fn reseed(&mut self, t: &str) -> Result<(), Infallible> {
            self.calls.push(format!("reseed {t:?}"));
            Ok(())
        }
        fn has_coordinator(&self) -> bool {
            self.coordinator
        }
        fn submit(&mut self, t: &str, m: bool) -> Result<(), Infallible> {
            self.calls.push(format!("submit {t:?} {m}"));
            Ok(())
        }
    }

    fn log(correcting: bool, coordinator: bool) -> Log {
        Log {
            correcting,
            coordinator,
            ..Default::default()
        }
    }

    #[test]
    fn stop_phrase_command_literal_transform() {
        let mut s = log(true, true);
        assert!(handle_final(&mut s, Some("Stop dictation. "), false, "stop dictation").unwrap());
        assert_eq!(s.calls, ["sync \"\"", "reseed \"\""]);
        let mut s = log(true, true);
        assert!(!handle_final(&mut s, Some("New line. "), false, "").unwrap());
        assert_eq!(s.calls, ["sync \"\\n\"", "reseed \"\""]);
        let mut s = log(true, true);
        handle_final(&mut s, Some("Literally scratch that. "), false, "").unwrap();
        assert_eq!(
            s.calls,
            ["sync \"scratch that. \"", "reseed \"scratch that. \""]
        );
        let mut s = log(false, true);
        handle_final(&mut s, Some("New line. "), false, "").unwrap();
        assert_eq!(s.calls, ["submit \"New line. \" false"]);
        let mut s = log(true, true);
        handle_final(&mut s, Some("New line. "), true, "").unwrap(); // chain
        assert_eq!(s.calls, ["submit \"New line. \" true"]);
        let mut s = log(true, false);
        assert!(!handle_final(&mut s, None, false, "x").unwrap());
        assert!(!handle_final(&mut s, Some(""), false, "x").unwrap());
        assert!(s.calls.is_empty());
    }

    #[test]
    fn voice_stop_and_copy() {
        let mut s = log(true, false);
        let f = Some("Send the report. Stop dictation.");
        assert!(finish_voice_stop(&mut s, f, "stop dictation", false).unwrap());
        assert_eq!(
            s.calls,
            ["sync \"Send the report.\"", "reseed \"Send the report.\""]
        );
        let mut s = log(true, false);
        execute_voice_command(&mut s, "copy").unwrap();
        assert_eq!(
            s.calls,
            ["sync \"\"", "clip \"prev.\"", "reseed \" prev. \""]
        );
        let mut s = log(true, false);
        execute_voice_command(&mut s, "tab").unwrap();
        assert_eq!(s.calls, ["sync \"\"", "key Tab", "reset", "reseed \"\""]);
    }
}
