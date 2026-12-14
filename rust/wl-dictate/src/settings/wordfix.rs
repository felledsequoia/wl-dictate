//! `wl-dictate --wordfix-dialog [WORD...]`: the "Add word fix" dialog
//! (port of `wldictate/wordfix_dialog.py`).
//!
//! Python's dialog got the recent words, the current rules and an
//! `on_save` callback from the tray. As its own process it takes the recent
//! words (most recent first) as arguments, reads the rules from the config
//! file, and saves `word_fixes` itself (a live setting: no worker restart).

use std::cell::RefCell;
use std::process::ExitCode;
use std::rc::Rc;

use slint::{ComponentHandle, ModelRc, SharedString, VecModel};
use wldictate_core::config::raw::{Key, Map, Raw};
use wldictate_core::wordfix_recent::{existing_rule, merge_rule};
use wldictate_io::config_file::{config_path, load_from};

use super::model::{get_path, map_pairs, set_path};
use super::save::persist;
use super::ui::WordFixDialog;

fn rules_now() -> (Map, Vec<(String, String)>) {
    let config = load_from(&config_path(), &[]).config;
    let rules = map_pairs(get_path(&config, "word_fixes"));
    (config, rules)
}

/// `_heard_changed`: the note, and the wanted text of an existing rule.
fn existing_note(heard: &str) -> Option<(String, String)> {
    let (_, rules) = rules_now();
    let i = existing_rule(rules.iter().map(|(k, _)| k.as_str()), heard)?;
    let current = rules[i].1.clone();
    let note = format!("There is already a fix for this word. Saving replaces it ({current}).");
    Some((current, note))
}

fn heard_changed(dialog: &WordFixDialog, heard: &str) {
    match existing_note(heard) {
        Some((current, note)) => {
            dialog.set_wanted(current.into());
            dialog.set_note(note.into());
        }
        None => dialog.set_note("".into()),
    }
}

/// `_save`: merge the rule into the file's `word_fixes`.
fn save_rule(heard: &str, wanted: &str) -> Result<(String, String), String> {
    let (config, rules) = rules_now();
    let keys = rules.iter().map(|(k, _)| k.as_str());
    let (keep, heard, wanted) = merge_rule(keys, heard, wanted).map_err(str::to_owned)?;
    let mut merged: Vec<(Key, Raw)> = keep
        .into_iter()
        .map(|i| (Key::str(&rules[i].0), Raw::str(&rules[i].1)))
        .collect();
    merged.push((Key::str(&heard), Raw::str(&wanted)));
    let mut after = config.clone();
    set_path(&mut after, "word_fixes", Raw::Map(merged));
    persist(&config_path(), &config, &after)
        .map_err(|e| format!("Could not save the config: {e}"))?;
    Ok((heard, wanted))
}

fn print_result(saved: bool, heard: &str, wanted: &str) {
    let line = serde_json::json!({"saved": saved, "heard": heard, "wanted": wanted});
    println!("{line}");
}

fn run(words: &[String]) -> Result<(), slint::PlatformError> {
    let dialog = WordFixDialog::new()?;
    slint::set_xdg_app_id(super::ui::APP_ID)?;
    let recent: Vec<SharedString> = words.iter().map(SharedString::from).collect();
    dialog.set_recent(ModelRc::new(VecModel::from(recent)));
    let first = words.first().cloned().unwrap_or_default();
    dialog.set_heard(first.as_str().into());
    heard_changed(&dialog, &first);
    let weak = dialog.as_weak();
    dialog.on_heard_edited(move |text| heard_changed(&weak.unwrap(), &text));
    let done = Rc::new(RefCell::new(false));
    let (weak, flag) = (dialog.as_weak(), done.clone());
    dialog.on_save(move || {
        let d = weak.unwrap();
        match save_rule(&d.get_heard(), &d.get_wanted()) {
            Ok((heard, wanted)) => {
                print_result(true, &heard, &wanted);
                *flag.borrow_mut() = true;
                let _ = slint::quit_event_loop();
            }
            Err(msg) => d.set_note(msg.into()),
        }
    });
    dialog.on_cancel(|| {
        let _ = slint::quit_event_loop();
    });
    dialog.show()?;
    dialog.invoke_focus_heard(i32::try_from(first.len()).unwrap_or(0));
    slint::run_event_loop()?;
    if !*done.borrow() {
        print_result(false, "", "");
    }
    Ok(())
}

pub fn main(words: &[String]) -> ExitCode {
    match run(words) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wl-dictate: word-fix dialog failed: {e}");
            ExitCode::FAILURE
        }
    }
}
