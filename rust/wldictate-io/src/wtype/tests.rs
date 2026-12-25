//! Device logic on a scripted host.

use std::cell::RefCell;
use std::convert::Infallible;
use std::rc::Rc;

use super::*;

#[derive(Default)]
struct Kb {
    sent: u64,
    fail: Option<&'static str>, // "bs" | "text" | "text-after-send"
    ops: Vec<String>,
}

/// Shared handle, as Python hands out one keyboard object.
#[derive(Clone, Default)]
struct KbH(Rc<RefCell<Kb>>);

impl KbH {
    fn with(kb: Kb) -> Self {
        Self(Rc::new(RefCell::new(kb)))
    }
    fn ops(&self) -> Vec<String> {
        self.0.borrow().ops.clone()
    }
}

impl Keyboard<Infallible> for KbH {
    fn keys_sent(&mut self) -> Result<u64, Infallible> {
        Ok(self.0.borrow().sent)
    }
    fn type_backspaces(&mut self, n: i64, _: i64) -> Result<(), String> {
        let mut k = self.0.borrow_mut();
        if k.fail == Some("bs") {
            return Err("boom".into());
        }
        k.ops.push(format!("bs {n}"));
        k.sent += n as u64;
        Ok(())
    }
    fn type_text(&mut self, t: &str, _: i64) -> Result<(), String> {
        let mut k = self.0.borrow_mut();
        match k.fail {
            Some("text") => Err("boom".into()),
            Some("text-after-send") => {
                k.sent += 1;
                Err("boom".into())
            }
            _ => {
                k.ops.push(format!("text {t}"));
                k.sent += t.chars().count() as u64;
                Ok(())
            }
        }
    }
    fn press_named(&mut self, key: &str) -> Result<(), String> {
        let mut k = self.0.borrow_mut();
        k.ops.push(format!("press {key}"));
        k.sent += 1;
        Ok(())
    }
    fn ctrl_tap(&mut self, c: &str) -> Result<(), String> {
        let mut k = self.0.borrow_mut();
        k.ops.push(format!("ctrl {c}"));
        k.sent += 1;
        Ok(())
    }
}

#[derive(Default)]
struct H {
    kb: Option<KbH>,
    runs: Vec<(Vec<String>, Option<String>)>,
    exit: i64,
    focused: String,
    clip: Clipboard,
    log: Vec<String>,
    restored: Vec<String>,
}

impl Host for H {
    type Err = Infallible;
    type Kb = KbH;
    fn vkbd(&mut self) -> Result<Option<KbH>, Infallible> {
        Ok(self.kb.clone())
    }
    fn vkbd_failed(&mut self, e: &str) -> Result<(), Infallible> {
        self.log.push(format!("virtual keyboard error: {e}"));
        Ok(())
    }
    fn run(
        &mut self,
        argv: &[String],
        input: Option<&str>,
    ) -> Result<RunOutcome<Infallible>, Infallible> {
        self.runs.push((argv.to_vec(), input.map(String::from)));
        Ok(Ok((self.exit, String::new())))
    }
    fn focused_class(&mut self) -> Result<String, Infallible> {
        Ok(self.focused.clone())
    }
    fn read_clipboard(&mut self) -> Result<Clipboard, Infallible> {
        Ok(self.clip.clone())
    }
    fn write_clipboard(&mut self, t: &str) -> Result<bool, Infallible> {
        self.clip = Clipboard::Text(t.to_string());
        Ok(true)
    }
    fn restore_clipboard_later(&mut self, p: String) -> Result<(), Infallible> {
        self.restored.push(p);
        Ok(())
    }
    fn log(&mut self, m: &str) -> Result<(), Infallible> {
        self.log.push(m.to_string());
        Ok(())
    }
}

fn cfg(delay: i64, press: i64) -> Config {
    Config {
        delay_ms: delay,
        press_delay_ms: press,
        electron_workaround: true,
        electron_classes: vec!["vesktop".into()],
    }
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
fn argv_shapes() {
    assert_eq!(
        rewrite_argv(&cfg(6, 40), 0, true),
        s(&["wtype", "-s", "40", "-d", "6", "-"])
    );
    assert_eq!(rewrite_argv(&cfg(0, 0), 0, true), s(&["wtype", "-"]));
    assert_eq!(
        rewrite_argv(&cfg(6, 0), 1, false),
        s(&["wtype", "-d", "6", "-s", "6", "-k", "BackSpace"])
    );
    let p = paste_argv(&cfg(0, 0), 2);
    assert_eq!(p.iter().filter(|a| *a == "BackSpace").count(), 2);
    assert_eq!(
        p[p.len() - 8..],
        s(&["-s", "10", "-M", "ctrl", "-k", "v", "-m", "ctrl"])
    );
}

#[test]
fn subprocess_path_and_failure() {
    let mut h = H::default();
    assert_eq!(
        rewrite(&mut h, &cfg(0, 0), 0, "").unwrap(),
        Some(String::new())
    );
    assert!(h.runs.is_empty());
    assert_eq!(
        rewrite(&mut h, &cfg(0, 0), 2, "hi").unwrap(),
        Some("hi".into())
    );
    assert_eq!(h.runs[0].1.as_deref(), Some("hi"));
    h.exit = 1;
    assert_eq!(rewrite(&mut h, &cfg(0, 0), 0, "x").unwrap(), None);
    assert_eq!(h.log, ["wtype failed: exit code 1"]);
}

#[test]
fn vkbd_retry_and_partial() {
    let mut h = H {
        kb: Some(KbH::default()),
        ..H::default()
    };
    assert_eq!(
        rewrite(&mut h, &cfg(0, 0), 2, "hello").unwrap(),
        Some("hello".into())
    );
    assert_eq!(h.kb.as_ref().unwrap().ops(), ["bs 2", "text hello"]);
    assert!(h.runs.is_empty());
    h.kb = Some(KbH::with(Kb {
        fail: Some("text"),
        ..Kb::default()
    }));
    assert_eq!(
        rewrite(&mut h, &cfg(0, 0), 0, "hi").unwrap(),
        Some("hi".into())
    );
    assert_eq!(h.runs.len(), 1); // nothing sent: subprocess retried
    h.kb = Some(KbH::with(Kb {
        fail: Some("text-after-send"),
        ..Kb::default()
    }));
    assert_eq!(rewrite(&mut h, &cfg(0, 0), 0, "hi").unwrap(), None);
    assert_eq!(h.runs.len(), 1); // keys landed: no retry
}

#[test]
fn bulk_paste() {
    let long = "x".repeat(200);
    let mut h = H {
        kb: Some(KbH::default()),
        focused: "Vesktop".into(),
        clip: Clipboard::Text("old".into()),
        ..H::default()
    };
    assert_eq!(
        rewrite_bulk(&mut h, &cfg(0, 0), 3, &long).unwrap(),
        Some(long.clone())
    );
    assert_eq!(h.kb.as_ref().unwrap().ops(), ["bs 3", "ctrl v"]);
    assert_eq!(h.restored, ["old"]);
    h.focused = "kitty".into();
    h.kb = None;
    rewrite_bulk(&mut h, &cfg(0, 0), 0, &long).unwrap();
    assert_eq!(h.runs.last().unwrap().1.as_deref(), Some(long.as_str()));
    assert!(press_key(&mut h, &cfg(0, 0), "Return").unwrap());
}

#[test]
fn bulk_paste_leaves_a_clipboard_it_cannot_restore() {
    let long = "x".repeat(200);
    let mut h = H {
        kb: Some(KbH::default()),
        focused: "Vesktop".into(),
        clip: Clipboard::Keep,
        ..H::default()
    };
    assert_eq!(
        rewrite_bulk(&mut h, &cfg(0, 0), 3, &long).unwrap(),
        Some(long.clone())
    );
    let typed = format!("text {long}");
    assert_eq!(h.kb.as_ref().unwrap().ops(), ["bs 3", typed.as_str()]);
    assert_eq!((h.clip.clone(), h.restored.len()), (Clipboard::Keep, 0));
    // Nothing copied: paste, nothing to put back.
    h.clip = Clipboard::Empty;
    h.kb = Some(KbH::default());
    rewrite_bulk(&mut h, &cfg(0, 0), 0, &long).unwrap();
    assert_eq!(h.kb.as_ref().unwrap().ops(), ["bs 0", "ctrl v"]);
    assert!(h.restored.is_empty());
}

#[test]
fn text_restorable_clipboards() {
    let wl_copy = [
        "text/plain",
        "text/plain;charset=utf-8",
        "TEXT",
        "STRING",
        "UTF8_STRING",
    ];
    assert!(text_restorable(&wl_copy));
    assert!(text_restorable(&[
        "text/html",
        "text/plain",
        "chromium/x-source-url"
    ]));
    assert!(!text_restorable(&["image/png"])); // a screenshot
    assert!(!text_restorable(&["image/png", "text/html"])); // a browser image copy
    let files = [
        "x-special/gnome-copied-files",
        "text/uri-list",
        "text/plain",
    ];
    assert!(!text_restorable(&files));
    assert!(!text_restorable(&[
        "text/plain",
        "x-kde-passwordManagerHint"
    ]));
    assert!(!text_restorable(&["application/pdf"]));
    assert!(!text_restorable::<&str>(&[]));
}
