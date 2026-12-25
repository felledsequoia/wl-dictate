//! `subprocess.run(argv, input=..., env=..., timeout=..., capture_output=True)`
//! for the typing helpers (wtype, wl-copy, wl-paste, hyprctl).

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use wldictate_core::pycompat::py_repr;
use wldictate_engines::http::fmt_g;
use wldictate_io::vkbd::py_oserror;

const POLL: Duration = Duration::from_millis(2);

/// Why a command did not finish; each carries Python's exception text.
#[derive(Debug)]
pub enum Fail {
    Timeout(String),
    NotFound(String),
    Os(String),
}

/// A finished command: exit code, stdout, stderr (lossy UTF-8).
pub struct Done {
    pub code: i64,
    pub stdout: String,
    /// The undecoded stdout (grim's PNG).
    pub stdout_raw: Vec<u8>,
    pub stderr: String,
}

fn argv_repr(argv: &[String]) -> String {
    let items: Vec<String> = argv.iter().map(|a| py_repr(a)).collect();
    format!("[{}]", items.join(", "))
}

fn reader(mut r: impl Read + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = r.read_to_end(&mut buf);
        let _ = tx.send(buf);
    });
    rx
}

/// The process environment's UTF-8 entries (what the Rust code reads and
/// edits). `std::env::vars()` panics on a non-Unicode entry; Python's
/// `os.environ.copy()` does not.
pub fn process_env() -> HashMap<String, String> {
    std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

/// Entries of the process environment that are not valid UTF-8: they ride
/// along untouched, as in Python's `subprocess` env copy.
fn non_utf8_process_env() -> Vec<(OsString, OsString)> {
    std::env::vars_os()
        .filter(|(k, v)| k.to_str().is_none() || v.to_str().is_none())
        .collect()
}

/// Start `argv` with `env` (replacing the environment), `input` written to
/// stdin; `output` makes its stdout and stderr.
fn spawn(
    argv: &[String],
    input: Option<&str>,
    env: &HashMap<String, String>,
    output: fn() -> Stdio,
) -> Result<Child, Fail> {
    let (prog, args) = argv.split_first().expect("non-empty argv");
    let spawned = Command::new(prog)
        .args(args)
        .env_clear()
        .envs(env)
        .envs(non_utf8_process_env())
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(output())
        .stderr(output())
        .spawn();
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Fail::NotFound(format!(
                "{}: {}",
                py_oserror(&e),
                py_repr(prog)
            )));
        }
        Err(e) => return Err(Fail::Os(py_oserror(&e))),
    };
    if let (Some(text), Some(mut stdin)) = (input, child.stdin.take()) {
        let text = text.to_owned();
        thread::spawn(move || {
            let _ = stdin.write_all(text.as_bytes()); // closes on drop
        });
    }
    Ok(child)
}

/// Wait for `child` to exit, killing it at `deadline`: its exit code, or
/// minus the signal that ended it.
fn wait(
    child: &mut Child,
    argv: &[String],
    timeout_s: f64,
    deadline: Instant,
) -> Result<i64, Fail> {
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() < deadline => thread::sleep(POLL),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Fail::Timeout(format!(
                    "Command '{}' timed out after {} seconds",
                    argv_repr(argv),
                    fmt_g(timeout_s)
                )));
            }
            Err(e) => return Err(Fail::Os(py_oserror(&e))),
        }
    };
    Ok(status.code().map_or_else(
        || {
            use std::os::unix::process::ExitStatusExt;
            -i64::from(status.signal().unwrap_or(0))
        },
        i64::from,
    ))
}

fn deadline_after(timeout_s: f64) -> Instant {
    Instant::now() + Duration::from_secs_f64(timeout_s.max(0.0))
}

/// Run `argv` with `env` (replacing the environment), `input` on stdin.
pub fn run(
    argv: &[String],
    input: Option<&str>,
    env: &HashMap<String, String>,
    timeout_s: f64,
) -> Result<Done, Fail> {
    let mut child = spawn(argv, input, env, Stdio::piped)?;
    let out = reader(child.stdout.take().expect("piped"));
    let err = reader(child.stderr.take().expect("piped"));
    let deadline = deadline_after(timeout_s);
    let code = wait(&mut child, argv, timeout_s, deadline)?;
    // A daemonizing child may keep the pipes open: never wait past the
    // deadline for them (and run such commands with `run_status`).
    let left = || deadline.saturating_duration_since(Instant::now()).max(POLL);
    let stdout = out.recv_timeout(left()).unwrap_or_default();
    let stderr = err.recv_timeout(left()).unwrap_or_default();
    Ok(Done {
        code,
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stdout_raw: stdout,
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    })
}

/// Run a command that daemonizes (wl-copy) for its exit code alone, its
/// output discarded. wl-copy's forked server points only stdin and stdout
/// at /dev/null: a captured stderr stays open, and `run` then waits out
/// the whole timeout on every call.
pub fn run_status(
    argv: &[String],
    input: Option<&str>,
    env: &HashMap<String, String>,
    timeout_s: f64,
) -> Result<i64, Fail> {
    let deadline = deadline_after(timeout_s);
    let mut child = spawn(argv, input, env, Stdio::null)?;
    wait(&mut child, argv, timeout_s, deadline)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> HashMap<String, String> {
        process_env()
    }

    #[test]
    fn runs_with_input_and_reports_failures() {
        let argv = ["cat".to_owned()];
        let d = run(&argv, Some("héllo"), &env(), 5.0).unwrap();
        assert_eq!((d.code, d.stdout.as_str()), (0, "héllo"));
        let argv = ["sleep".to_owned(), "5".to_owned()];
        assert!(matches!(
            run(&argv, None, &env(), 0.05),
            Err(Fail::Timeout(_))
        ));
        let argv = ["wld-no-such-program".to_owned()];
        match run(&argv, None, &env(), 1.0) {
            Err(Fail::NotFound(m)) => assert_eq!(
                m,
                "[Errno 2] No such file or directory: 'wld-no-such-program'"
            ),
            _ => panic!("expected NotFound"),
        }
    }

    #[test]
    fn status_run_does_not_wait_for_a_server_left_holding_stderr() {
        // As wl-copy: the parent exits, a forked server keeps stderr.
        let argv = ["sh", "-c", "sleep 3 </dev/null >/dev/null & exit 0"].map(String::from);
        let t = Instant::now();
        assert_eq!(run_status(&argv, Some("text"), &env(), 5.0).unwrap(), 0);
        assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
        let argv = ["sh", "-c", "exit 3"].map(String::from);
        assert_eq!(run_status(&argv, None, &env(), 5.0).unwrap(), 3);
        let argv = ["sleep".to_owned(), "5".to_owned()];
        assert!(matches!(
            run_status(&argv, None, &env(), 0.05),
            Err(Fail::Timeout(_))
        ));
    }
}
