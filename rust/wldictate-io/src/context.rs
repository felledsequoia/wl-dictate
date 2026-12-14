//! Screen context for contextual dictation (`wldictate/transform.py`,
//! part 2): primary selection and clipboard via `wl-paste`, a screenshot of
//! the focused window via `hyprctl` + `grim`. Every source degrades to
//! empty on failure.
//!
//! The commands run through [`Host::run`] (Python's `subprocess.run` while
//! Python is the host); this module owns the argv, timeouts and decisions.

use std::fmt::Display;

use serde_json::Value;
use wldictate_core::transform::prompt::truncate;

/// Cap the screenshot's long edge (vision models resample anyway; smaller
/// images prefill faster and cost fewer tokens).
pub const SCREENSHOT_MAX_EDGE: f64 = 1120.0;
pub const WL_PASTE_TIMEOUT_S: f64 = 0.5;
pub const HYPRCTL_TIMEOUT_S: f64 = 1.0;
pub const GRIM_TIMEOUT_S: f64 = 2.0;
/// Window titles are capped at this many characters.
pub const TITLE_MAX_CHARS: i64 = 300;

/// How a command's stdout is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Read {
    /// Text, undecodable bytes replaced (`errors="replace"`).
    TextReplace,
    /// Text, undecodable bytes are an error.
    Text,
    Bytes,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Out {
    Text(String),
    Bytes(Vec<u8>),
}

pub trait Host {
    type Err: Display;
    /// Python's `except Exception` catches this error.
    fn catches(&self, _e: &Self::Err) -> bool {
        true
    }
    /// Run `argv` with output captured; (return code, stdout).
    fn run(&mut self, argv: &[String], timeout: f64, read: Read) -> Result<(i64, Out), Self::Err>;
    /// (class, title) of the focused window; ("", "") if unknown.
    fn focused_window(&mut self) -> Result<(String, String), Self::Err>;
}

/// A screen context's fields.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScreenContext {
    pub window_class: String,
    pub window_title: String,
    pub selection: String,
    pub clipboard: String,
    pub screenshot: Option<Vec<u8>>,
}

/// `Ok(None)` for an error Python's `except Exception` catches.
fn caught<H: Host, T>(h: &H, r: Result<T, H::Err>) -> Result<Option<T>, H::Err> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if h.catches(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_owned()).collect()
}

/// `wl-paste [args] --no-newline`; "" on failure or binary content.
pub fn wl_paste<H: Host>(h: &mut H, args: &[&str]) -> Result<String, H::Err> {
    let mut cmd = vec!["wl-paste"];
    cmd.extend_from_slice(args);
    cmd.push("--no-newline");
    let r = h.run(&argv(&cmd), WL_PASTE_TIMEOUT_S, Read::TextReplace);
    let Some((rc, out)) = caught(h, r)? else {
        return Ok(String::new());
    };
    match out {
        Out::Text(t) if rc == 0 && !t.contains('\0') => Ok(t), // \0: binary (image, ...)
        _ => Ok(String::new()),
    }
}

/// Python `str()` of a JSON scalar; `None` for arrays and objects.
fn py_str(v: &Value) -> Option<String> {
    Some(match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) if n.is_f64() => py_float_repr(n.as_f64()?),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        _ => return None,
    })
}

/// `repr(float)`: shortest round-trip digits, exponent outside 1e-4..1e16.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf" } else { "-inf" }.into();
    }
    let a = f.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{f:e}");
        let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
        let (sign, digits) = exp.strip_prefix('-').map_or(("+", exp), |d| ("-", d));
        return format!("{mant}e{sign}{digits:0>2}");
    }
    let s = format!("{f}");
    if s.contains('.') { s } else { s + ".0" }
}

/// A JSON number or bool as Python would compare it.
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// `x, y = data["at"]`: a two-element list or a two-character string.
fn pair_str(v: &Value) -> Option<(String, String)> {
    match v {
        Value::Array(a) if a.len() == 2 => Some((py_str(&a[0])?, py_str(&a[1])?)),
        Value::String(s) if s.chars().count() == 2 => {
            let mut cs = s.chars();
            Some((cs.next()?.to_string(), cs.next()?.to_string()))
        }
        _ => None,
    }
}

/// The grim argv for `hyprctl -j activewindow` output; `None` when the
/// window is unknown or has no area.
pub fn grim_argv(activewindow: &str) -> Option<Vec<String>> {
    let data: Value = serde_json::from_str(activewindow).ok()?;
    let data = data.as_object()?;
    let (x, y) = pair_str(data.get("at")?)?;
    let Value::Array(size) = data.get("size")? else {
        return None;
    };
    let [w, h] = size.as_slice() else {
        return None;
    };
    let (wn, hn) = (number(w)?, number(h)?);
    if wn <= 0.0 || hn <= 0.0 {
        return None;
    }
    let scale = (SCREENSHOT_MAX_EDGE / wn.max(hn)).min(1.0);
    let mut cmd = vec!["grim".to_owned()];
    if scale < 1.0 {
        cmd.extend(["-s".to_owned(), format!("{scale:.3}")]);
    }
    let geometry = format!("{x},{y} {}x{}", py_str(w)?, py_str(h)?);
    cmd.extend(["-g".to_owned(), geometry, "-".to_owned()]);
    Some(cmd)
}

/// PNG of the focused window via grim (Hyprland geometry); `None` on any
/// failure (grim missing, no focused window, X11, ...).
pub fn capture_screenshot<H: Host>(h: &mut H) -> Result<Option<Vec<u8>>, H::Err> {
    let cmd = argv(&["hyprctl", "-j", "activewindow"]);
    let r = h.run(&cmd, HYPRCTL_TIMEOUT_S, Read::Text);
    let Some((0, Out::Text(window))) = caught(h, r)? else {
        return Ok(None);
    };
    let Some(cmd) = grim_argv(&window) else {
        return Ok(None);
    };
    let r = h.run(&cmd, GRIM_TIMEOUT_S, Read::Bytes);
    match caught(h, r)? {
        Some((0, Out::Bytes(png))) if !png.is_empty() => Ok(Some(png)),
        _ => Ok(None),
    }
}

/// Best-effort screen context; every source degrades to ""/None on
/// failure. Runs on the transform worker thread; never the session loop.
pub fn capture_context<H: Host>(
    h: &mut H,
    max_chars: i64,
    include_screenshot: bool,
) -> Result<ScreenContext, H::Err> {
    let (window_class, window_title) = h.focused_window()?;
    let selection = truncate(&wl_paste(h, &["--primary"])?, max_chars);
    let clipboard = truncate(&wl_paste(h, &[])?, max_chars);
    let screenshot = if include_screenshot {
        capture_screenshot(h)?
    } else {
        None
    };
    Ok(ScreenContext {
        window_class,
        window_title: truncate(&window_title, TITLE_MAX_CHARS),
        selection,
        clipboard,
        screenshot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        calls: Vec<Vec<String>>,
        window: &'static str,
        paste: Result<(i64, &'static str), &'static str>,
    }

    impl Host for Fake {
        type Err = &'static str;
        fn run(
            &mut self,
            argv: &[String],
            _t: f64,
            read: Read,
        ) -> Result<(i64, Out), &'static str> {
            self.calls.push(argv.to_vec());
            match argv[0].as_str() {
                "wl-paste" => self.paste.map(|(rc, t)| (rc, Out::Text(t.into()))),
                "hyprctl" => Ok((0, Out::Text(self.window.into()))),
                _ => {
                    assert_eq!(read, Read::Bytes);
                    Ok((0, Out::Bytes(b"PNG".to_vec())))
                }
            }
        }
        fn focused_window(&mut self) -> Result<(String, String), &'static str> {
            Ok(("kitty".into(), "t".repeat(400)))
        }
    }

    fn fake(window: &'static str, paste: Result<(i64, &'static str), &'static str>) -> Fake {
        Fake {
            calls: vec![],
            window,
            paste,
        }
    }

    #[test]
    fn collects_and_truncates() {
        let mut f = fake(r#"{"at": [10, 20], "size": [2240, 1000]}"#, Ok((0, "x")));
        let c = capture_context(&mut f, 100, true).unwrap();
        assert_eq!(
            (c.selection.as_str(), c.window_title.chars().count()),
            ("x", 312)
        );
        assert_eq!(c.screenshot.as_deref(), Some(&b"PNG"[..]));
        assert_eq!(f.calls[0], ["wl-paste", "--primary", "--no-newline"]);
        assert_eq!(
            f.calls[3],
            ["grim", "-s", "0.500", "-g", "10,20 2240x1000", "-"]
        );
    }

    #[test]
    fn degrades_on_failure() {
        let mut f = fake("{}", Err("slow"));
        let c = capture_context(&mut f, 10, true).unwrap();
        assert_eq!(
            (c.selection, c.clipboard, c.screenshot),
            (String::new(), String::new(), None)
        );
        let mut f = fake("[]", Ok((0, "PNG\0binary")));
        assert_eq!(capture_context(&mut f, 10, false).unwrap().clipboard, "");
    }

    #[test]
    fn grim_geometry_like_python() {
        let g = |s| grim_argv(s).map(|v| v.join(" "));
        assert_eq!(
            g(r#"{"at": [0, 0], "size": [800, 600]}"#).unwrap(),
            "grim -g 0,0 800x600 -"
        );
        assert_eq!(
            g(r#"{"at": "ab", "size": [1.5, true]}"#).unwrap(),
            "grim -g a,b 1.5xTrue -"
        );
        assert_eq!(g(r#"{"at": [0, 0], "size": [0, 600]}"#), None);
        assert_eq!(g(r#"{"at": [0, 0], "size": ["8", 6]}"#), None);
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(1e-5), "1e-05");
        assert_eq!(py_float_repr(2.0), "2.0");
    }
}
