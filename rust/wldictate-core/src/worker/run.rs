//! The worker's main flow (`run()` in `wldictate/worker.py`): the startup
//! sequence, then the command loop that starts/stops sessions on tray
//! commands until `quit` or EOF.
//!
//! Objects (config, model, capture manager, hands-free controller, the
//! stdin reader, session threads) stay behind [`Worker`]; this module owns
//! the order, the decisions and the messages.

use std::fmt::Display;

/// `commands.get(timeout=...)` between idle ticks.
pub const COMMAND_WAIT_S: f64 = 0.2;

/// One read from the command queue.
#[derive(Debug, Clone, PartialEq)]
pub enum Next<D> {
    /// Nothing arrived within the timeout.
    Empty,
    /// `quit`, or EOF on stdin (the parent died).
    Quit,
    Stop,
    Wake(bool),
    Start {
        mode: String,
        device: D,
        device_name: Option<String>,
    },
    /// A valid command this loop does not act on.
    Other,
}

/// What a new session runs.
#[derive(Debug)]
pub struct Launch<D, T> {
    /// The parakeet-batch engine (record, then decode once).
    pub batch: bool,
    pub device: D,
    pub device_name: Option<String>,
    pub mode: String,
    pub transformer: Option<T>,
    /// Started by the wake phrase: keep the queued audio.
    pub woke: bool,
}

pub trait Worker {
    type Err: Display;
    /// A device as the tray sends it (an index or none).
    type D: Clone;
    /// A contextual transformer.
    type T;
    /// Python's `except Exception` catches this error.
    fn catches(&self, _e: &Self::Err) -> bool {
        true
    }
    /// The error is `TransformUnavailable`.
    fn transform_unavailable(&self, e: &Self::Err) -> bool;
    fn log(&mut self, msg: String) -> Result<(), Self::Err>;
    fn emit_error(&mut self, msg: String) -> Result<(), Self::Err>;
    fn notify(&mut self, msg: String) -> Result<(), Self::Err>;
    fn next(&mut self, timeout: f64) -> Result<Next<Self::D>, Self::Err>;
    fn session_running(&mut self) -> Result<bool, Self::Err>;
    /// Between sessions: idle model unload, wake-listener upkeep.
    fn idle(&mut self) -> Result<(), Self::Err>;
    fn set_wake(&mut self, on: bool) -> Result<(), Self::Err>;
    /// A session thread exists (alive or finished, not yet reaped).
    fn has_session(&mut self) -> Result<bool, Self::Err>;
    /// Set the stop flag and join the session thread for `timeout`;
    /// true when it is still alive.
    fn stop_and_join(&mut self, timeout: f64) -> Result<bool, Self::Err>;
    /// Forget the thread; idle time counts from the end of dictation.
    fn reap(&mut self) -> Result<(), Self::Err>;
    fn make_transformer(&mut self) -> Result<Self::T, Self::Err>;
    fn resolve_by_name(&mut self, name: &str, fallback: Self::D) -> Result<Self::D, Self::Err>;
    /// Remember the mic the tray asked for (the wake listener uses it).
    fn set_mic(&mut self, device: &Self::D, name: Option<&str>) -> Result<(), Self::Err>;
    /// Pause the wake listener; true when it had just heard the wake phrase.
    fn pause_wake(&mut self) -> Result<bool, Self::Err>;
    fn start(&mut self, launch: Launch<Self::D, Self::T>) -> Result<(), Self::Err>;
    fn shutdown_captures(&mut self) -> Result<(), Self::Err>;
}

/// Loop settings from the config.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub contextual_enabled: bool,
    pub batch_engine: bool,
    pub join_timeout_s: f64,
}

const CONTEXTUAL: &str = "contextual";

fn stop_session<W: Worker>(w: &mut W, s: &Settings) -> Result<(), W::Err> {
    if !w.has_session()? {
        return Ok(());
    }
    if w.stop_and_join(s.join_timeout_s)? {
        w.emit_error("session thread did not stop in time".into())?;
    }
    w.reap()
}

/// The contextual transformer for a start command: `Ok(None)` in standard
/// mode, `Err(())` when the session must not start (already reported).
fn transformer<W: Worker>(
    w: &mut W,
    s: &Settings,
    mode: &str,
) -> Result<Result<Option<W::T>, ()>, W::Err> {
    if mode != CONTEXTUAL {
        return Ok(Ok(None));
    }
    if !s.contextual_enabled {
        let msg = "contextual dictation is disabled (contextual.enabled)";
        w.emit_error(msg.into())?;
        return Ok(Err(()));
    }
    if s.batch_engine {
        let msg = r#"contextual dictation is unavailable with engine "parakeet-batch""#;
        w.emit_error(msg.into())?;
        return Ok(Err(()));
    }
    match w.make_transformer() {
        Ok(t) => Ok(Ok(Some(t))),
        Err(e) if w.transform_unavailable(&e) => {
            w.emit_error(format!("contextual dictation unavailable: {e}"))?;
            if let Err(n) = w.notify(format!("Contextual dictation unavailable: {e}"))
                && !w.catches(&n)
            {
                return Err(n);
            }
            Ok(Err(())) // standard mode is unaffected; session not started
        }
        Err(e) => Err(e),
    }
}

fn start<W: Worker>(
    w: &mut W,
    s: &Settings,
    mode: String,
    device: W::D,
    device_name: Option<String>,
) -> Result<(), W::Err> {
    if w.session_running()? {
        return w.log("start ignored: session already active".into());
    }
    let Ok(transformer) = transformer(w, s, &mode)? else {
        return Ok(());
    };
    // Re-resolve by name at start time: indices drift.
    let device = match device_name.as_deref() {
        Some(name) if !name.is_empty() => w.resolve_by_name(name, device)?,
        _ => device,
    };
    w.set_mic(&device, device_name.as_deref())?;
    let woke = w.pause_wake()?; // the session owns the mic now
    stop_session(w, s)?; // reap a session that ended by voice stop
    w.start(Launch {
        batch: s.batch_engine,
        device,
        device_name,
        mode,
        transformer,
        woke,
    })
}

/// The command loop until `quit` or EOF, then the shutdown sequence.
pub fn command_loop<W: Worker>(w: &mut W, s: &Settings) -> Result<(), W::Err> {
    loop {
        if !w.session_running()? {
            // Between sessions (also after a voice stop ended one by itself).
            w.idle()?;
        }
        match w.next(COMMAND_WAIT_S)? {
            Next::Empty | Next::Other => {}
            Next::Quit => break,
            Next::Stop => stop_session(w, s)?,
            Next::Wake(on) => w.set_wake(on)?,
            Next::Start {
                mode,
                device,
                device_name,
            } => start(w, s, mode, device, device_name)?,
        }
    }
    w.pause_wake()?;
    stop_session(w, s)?;
    w.shutdown_captures()?;
    w.log("worker exiting".into())
}

/// Startup objects and probes (before the command loop).
pub trait Boot {
    type Err: Display;
    fn catches(&self, _e: &Self::Err) -> bool {
        true
    }
    fn log(&mut self, msg: String) -> Result<(), Self::Err>;
    fn config_warnings(&mut self) -> Result<Vec<String>, Self::Err>;
    fn pin_gpu(&mut self) -> Result<(), Self::Err>;
    /// Downgrade the contextual profile to one this machine can run.
    fn autoselect_profile(&mut self) -> Result<Vec<String>, Self::Err>;
    /// `_load_engine`: the engine name, or `None` when no model loaded.
    fn load_engine(&mut self) -> Result<Option<String>, Self::Err>;
    /// `cfg.engine = engine` (in memory: reflects a whisper fallback).
    fn set_engine(&mut self, engine: &str) -> Result<(), Self::Err>;
    /// Wrap the loaded model for idle unload (`idle_unload` false: never).
    fn manage_model(&mut self, engine: &str, idle_unload: bool) -> Result<(), Self::Err>;
    fn emit_ready(&mut self) -> Result<(), Self::Err>;
    /// The configured mic name, if any (resolved to an index by name).
    fn resolve_mic(&mut self) -> Result<(), Self::Err>;
    /// Pre-open the mic (persistent capture only; else `Ok(false)`).
    fn preopen(&mut self) -> Result<bool, Self::Err>;
    /// Hands-free controller + stdin reader.
    fn start_inputs(&mut self) -> Result<(), Self::Err>;
}

/// Startup in order; false when no model could be loaded (exit 1).
pub fn boot<B: Boot>(b: &mut B, contextual_enabled: bool) -> Result<bool, B::Err> {
    for warning in b.config_warnings()? {
        b.log(format!("config: {warning}"))?;
    }
    b.pin_gpu()?;
    // Pick a contextual profile this machine can actually run before the
    // first transform, so it fails loudly here, not silently on connect.
    if contextual_enabled {
        for note in b.autoselect_profile()? {
            b.log(format!("contextual: {note}"))?;
        }
    }
    let Some(engine) = b.load_engine()? else {
        return Ok(false);
    };
    let cloud = engine == super::engine::CLOUD_ENGINE;
    if !cloud {
        b.set_engine(&engine)?;
    }
    b.manage_model(&engine, !cloud)?; // nothing to free for a remote backend
    b.emit_ready()?;
    b.resolve_mic()?;
    // Pre-open the mic now: the one-time USB isochronous bandwidth
    // negotiation happens at boot, not mid-playback on the first toggle.
    match b.preopen() {
        Ok(true) => b.log("persistent capture pre-opened".into())?,
        Ok(false) => {}
        Err(e) if b.catches(&e) => {
            b.log(format!(
                "capture pre-open failed (will retry on start): {e}"
            ))?;
        }
        Err(e) => return Err(e),
    }
    b.start_inputs()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        cmds: Vec<Next<i32>>,
        running: bool,
        session: bool,
        stuck: bool,
        no_transform: bool,
        out: Vec<String>,
    }

    impl Worker for Fake {
        type Err = String;
        type D = i32;
        type T = &'static str;
        fn transform_unavailable(&self, _e: &String) -> bool {
            true
        }
        fn log(&mut self, m: String) -> Result<(), String> {
            self.out.push(format!("log {m}"));
            Ok(())
        }
        fn emit_error(&mut self, m: String) -> Result<(), String> {
            self.out.push(format!("error {m}"));
            Ok(())
        }
        fn notify(&mut self, _m: String) -> Result<(), String> {
            Err("no notifier".into()) // swallowed
        }
        fn next(&mut self, _t: f64) -> Result<Next<i32>, String> {
            Ok(if self.cmds.is_empty() {
                Next::Quit
            } else {
                self.cmds.remove(0)
            })
        }
        fn session_running(&mut self) -> Result<bool, String> {
            Ok(self.running)
        }
        fn idle(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn set_wake(&mut self, on: bool) -> Result<(), String> {
            self.out.push(format!("wake {on}"));
            Ok(())
        }
        fn has_session(&mut self) -> Result<bool, String> {
            Ok(self.session)
        }
        fn stop_and_join(&mut self, t: f64) -> Result<bool, String> {
            self.out.push(format!("join {t}"));
            Ok(self.stuck)
        }
        fn reap(&mut self) -> Result<(), String> {
            self.session = false;
            Ok(())
        }
        fn make_transformer(&mut self) -> Result<&'static str, String> {
            if self.no_transform {
                Err("no key".into())
            } else {
                Ok("llm")
            }
        }
        fn resolve_by_name(&mut self, _n: &str, f: i32) -> Result<i32, String> {
            Ok(f + 100)
        }
        fn set_mic(&mut self, d: &i32, _n: Option<&str>) -> Result<(), String> {
            self.out.push(format!("mic {d}"));
            Ok(())
        }
        fn pause_wake(&mut self) -> Result<bool, String> {
            Ok(false)
        }
        fn start(&mut self, l: Launch<i32, &'static str>) -> Result<(), String> {
            self.out
                .push(format!("start {} {} {:?}", l.mode, l.device, l.transformer));
            self.session = true;
            Ok(())
        }
        fn shutdown_captures(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    const S: Settings = Settings {
        contextual_enabled: true,
        batch_engine: false,
        join_timeout_s: 90.0,
    };

    fn start_cmd(mode: &str, name: Option<&str>) -> Next<i32> {
        Next::Start {
            mode: mode.into(),
            device: 3,
            device_name: name.map(Into::into),
        }
    }

    #[test]
    fn start_stop_and_shutdown() {
        let mut w = Fake {
            cmds: vec![
                start_cmd("contextual", Some("C920")),
                Next::Wake(true),
                Next::Stop,
            ],
            stuck: true,
            ..Fake::default()
        };
        command_loop(&mut w, &S).unwrap();
        assert_eq!(
            w.out,
            [
                "mic 103",
                "start contextual 103 Some(\"llm\")",
                "wake true",
                "join 90",
                "error session thread did not stop in time",
                "log worker exiting"
            ]
        );
    }

    #[test]
    fn refused_starts() {
        let mut w = Fake {
            cmds: vec![start_cmd("contextual", None), start_cmd("standard", None)],
            no_transform: true,
            running: false,
            ..Fake::default()
        };
        command_loop(&mut w, &S).unwrap();
        assert_eq!(w.out[0], "error contextual dictation unavailable: no key");
        assert_eq!(w.out[2], "start standard 3 None");
        let mut w = Fake {
            cmds: vec![start_cmd("standard", None)],
            running: true,
            ..Fake::default()
        };
        command_loop(&mut w, &S).unwrap();
        assert_eq!(w.out[0], "log start ignored: session already active");
    }
}
