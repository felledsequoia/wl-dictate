//! The D-Bus conversation with `org.freedesktop.portal.Desktop`, blocking,
//! on one thread per session. Request/Response handling follows
//! `settings::portal` (subscribe first, then call, then wait for `Response`).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread::JoinHandle;

use zbus::Message;
use zbus::blocking::{Connection, MessageIterator, Proxy};
use zbus::zvariant::{DeserializeDict, ObjectPath, OwnedObjectPath, OwnedValue, Type, Value};

use super::{Outcome, msg_for, report_for, shortcut_specs};
use crate::settings::portal::request_path;
use crate::settings::ui::APP_ID;
use crate::tray::binds::{ApplyReport, Bind, NO_PORTAL};
use crate::tray::msg::Msg;

const DEST: &str = "org.freedesktop.portal.Desktop";
const OBJECT: &str = "/org/freedesktop/portal/desktop";
const SHORTCUTS: &str = "org.freedesktop.portal.GlobalShortcuts";
const REGISTRY: &str = "org.freedesktop.host.portal.Registry";
const SESSION: &str = "org.freedesktop.portal.Session";
const SESSION_BASE: &str = "/org/freedesktop/portal/desktop/session";
/// Private signal the tray sends itself to wake the thread for shutdown.
const STOP: (&str, &str, &str) = ("/org/wldictate/hotkeys", "org.wldictate.Hotkeys", "Stop");
const CREATE_TOKEN: &str = "wldictate_create";
const BIND_TOKEN: &str = "wldictate_bind";
const SESSION_TOKEN: &str = "wldictate_session";
const CANCELLED: &str =
    "Shortcuts were not confirmed; set a key again in Settings or use the tray menu";

/// Why a step ended the session.
enum Fail {
    Stopped,
    Why(String),
}

fn bus(e: zbus::Error) -> Fail {
    Fail::Why(format!("Global shortcuts failed: {e}"))
}

/// Everything the session thread needs.
pub struct Job {
    pub binds: Vec<Bind>,
    pub tx: Sender<Msg>,
    pub muted: Arc<AtomicBool>,
    pub outcome: Outcome,
}

/// A running session thread.
pub struct Worker {
    conn: Connection,
    join: JoinHandle<()>,
}

impl Worker {
    /// Wake the thread, which closes its session and ends; wait for it.
    pub fn stop(self) {
        let me = self.conn.unique_name().map(|n| n.as_str().to_owned());
        let (path, iface, member) = STOP;
        let _ = self
            .conn
            .emit_signal(me.as_deref(), path, iface, member, &());
        let _ = self.join.join();
    }
}

#[derive(Debug, DeserializeDict, Type)]
#[zvariant(signature = "a{sv}")]
struct Results {
    session_handle: Option<OwnedValue>,
    shortcuts: Option<Vec<(String, HashMap<String, OwnedValue>)>>,
}

/// Does this desktop's portal offer GlobalShortcuts (any version)?
pub fn available() -> bool {
    let Ok(conn) = Connection::session() else {
        return false;
    };
    let Ok(proxy) = Proxy::new(&conn, DEST, OBJECT, SHORTCUTS) else {
        return false;
    };
    proxy.get_property::<u32>("version").is_ok()
}

/// Connect, subscribe, and run the session on a new thread.
pub fn start(job: Job) -> Result<Worker, String> {
    let conn = Connection::session().map_err(|_| NO_PORTAL.to_owned())?;
    let rule = format!("type='signal',sender='{DEST}'");
    let added = conn.call_method(
        Some("org.freedesktop.DBus"),
        "/org/freedesktop/DBus",
        Some("org.freedesktop.DBus"),
        "AddMatch",
        &(rule,),
    );
    added.map_err(|e| format!("Global shortcuts failed: {e}"))?;
    let events = MessageIterator::from(&conn);
    let c = conn.clone();
    let join = std::thread::Builder::new()
        .name("portal-hotkeys".into())
        .spawn(move || drive(&c, events, &job))
        .map_err(|e| e.to_string())?;
    Ok(Worker { conn, join })
}

fn drive(conn: &Connection, mut events: MessageIterator, job: &Job) {
    let mut session = None;
    let opened = open(conn, &mut events, &job.binds, &mut session);
    let result = match opened {
        Err(Fail::Stopped) => return close(conn, session.as_deref()),
        Err(Fail::Why(why)) => Err(why),
        Ok(report) => Ok(report),
    };
    let ok = result.is_ok();
    if let Ok(mut o) = job.outcome.lock() {
        *o = Some(result.clone());
    }
    let _ = job.tx.send(Msg::HotkeysBound(job.binds.clone(), result));
    if let (true, Some(path)) = (ok, session.as_deref()) {
        listen(&mut events, job, path);
    }
    close(conn, session.as_deref());
}

fn open(
    conn: &Connection,
    events: &mut MessageIterator,
    binds: &[Bind],
    session: &mut Option<String>,
) -> Result<ApplyReport, Fail> {
    let me = conn.unique_name().map_or(String::new(), |n| n.to_string());
    super::appinfo::ensure();
    register_app(conn);
    let handle = create_session(conn, events, &me)?;
    *session = Some(handle.clone());
    let specs: Vec<_> = shortcut_specs(binds).into_iter().map(spec).collect();
    let options = HashMap::from([("handle_token", Value::from(BIND_TOKEN))]);
    let path = ObjectPath::try_from(handle.as_str()).map_err(|e| Fail::Why(e.to_string()))?;
    call(conn, "BindShortcuts", &(path, specs, "", options))?;
    let bound = response(events, &request_path(&me, BIND_TOKEN))?;
    let list = bound.shortcuts.unwrap_or_default();
    let accepted: Vec<_> = list.into_iter().map(accepted).collect();
    Ok(report_for(binds, &accepted))
}

/// Desktops tell apps apart by id; a program outside a sandbox has none
/// until it registers one (`org.freedesktop.host.portal.Registry`, portal
/// 1.19+). Without it GNOME answers "An app id is required". Best effort:
/// an older portal or a sandbox (id already known) just refuses.
fn register_app(conn: &Connection) {
    let options = HashMap::<&str, Value>::new();
    let reply = conn.call_method(
        Some(DEST),
        OBJECT,
        Some(REGISTRY),
        "Register",
        &(APP_ID, options),
    );
    if let Err(e) = reply {
        eprintln!("hotkeys: portal app registration: {e}");
    }
}

/// `CreateSession`; the session handle the portal answers with.
fn create_session(
    conn: &Connection,
    events: &mut MessageIterator,
    me: &str,
) -> Result<String, Fail> {
    let create = HashMap::from([
        ("handle_token", Value::from(CREATE_TOKEN)),
        ("session_handle_token", Value::from(SESSION_TOKEN)),
    ]);
    call(conn, "CreateSession", &(create,))?;
    let made = response(events, &request_path(me, CREATE_TOKEN))?;
    let who = me.trim_start_matches(':').replace('.', "_");
    let fallback = format!("{SESSION_BASE}/{who}/{SESSION_TOKEN}");
    Ok(made.session_handle.and_then(path_text).unwrap_or(fallback))
}

fn spec(
    (id, description, trigger): (&'static str, String, String),
) -> (&'static str, HashMap<&'static str, Value<'static>>) {
    let mut props = HashMap::from([("description", Value::from(description))]);
    // An empty trigger (a keycode-only key) leaves the choice to the
    // desktop's dialog instead of sending text the portal cannot parse.
    if !trigger.is_empty() {
        props.insert("preferred_trigger", Value::from(trigger));
    }
    (id, props)
}

fn accepted((id, props): (String, HashMap<String, OwnedValue>)) -> (String, String) {
    let text = props.get("trigger_description");
    let text = text.and_then(|v| String::try_from(v.try_clone().ok()?).ok());
    (id, text.unwrap_or_default())
}

fn path_text(v: OwnedValue) -> Option<String> {
    let copy = v.try_clone().ok()?;
    String::try_from(v)
        .ok()
        .or_else(|| OwnedObjectPath::try_from(copy).ok().map(|p| p.to_string()))
}

fn call<B>(conn: &Connection, method: &str, body: &B) -> Result<(), Fail>
where
    B: serde::Serialize + Type,
{
    let reply = conn.call_method(Some(DEST), OBJECT, Some(SHORTCUTS), method, body);
    reply.map(|_| ()).map_err(bus)
}

/// Wait for the `Response` of the request at `path`.
fn response(events: &mut MessageIterator, path: &str) -> Result<Results, Fail> {
    for msg in events.by_ref() {
        let msg = msg.map_err(bus)?;
        match (member(&msg), msg_path(&msg) == path) {
            (m, _) if m == STOP.2 => return Err(Fail::Stopped),
            (m, true) if m == "Response" => return parse_response(&msg),
            _ => {}
        }
    }
    Err(Fail::Stopped)
}

fn parse_response(msg: &Message) -> Result<Results, Fail> {
    let (code, results): (u32, Results) = msg.body().deserialize().map_err(bus)?;
    match code {
        0 => Ok(results),
        1 => Err(Fail::Why(CANCELLED.into())),
        other => Err(Fail::Why(format!(
            "Global shortcuts failed (portal code {other})"
        ))),
    }
}

fn member(msg: &Message) -> String {
    msg.header()
        .member()
        .map(|m| m.to_string())
        .unwrap_or_default()
}

fn msg_path(msg: &Message) -> String {
    msg.header()
        .path()
        .map(|p| p.to_string())
        .unwrap_or_default()
}

/// Turn Activated / Deactivated into tray verbs until stopped or closed.
fn listen(events: &mut MessageIterator, job: &Job, session: &str) {
    for msg in events.by_ref() {
        let Ok(msg) = msg else { return };
        let name = member(&msg);
        match name.as_str() {
            m if m == STOP.2 => return,
            "Closed" if msg_path(&msg) == session => return,
            "Activated" | "Deactivated" => forward(&msg, job, session, name == "Activated"),
            _ => {}
        }
    }
}

type Signal = (OwnedObjectPath, String, u64, HashMap<String, OwnedValue>);

fn forward(msg: &Message, job: &Job, session: &str, pressed: bool) {
    let Ok((path, id, _, _)) = msg.body().deserialize::<Signal>() else {
        return;
    };
    if path.as_str() != session || job.muted.load(Ordering::Relaxed) {
        return;
    }
    if let Some(m) = msg_for(&job.binds, &id, pressed) {
        let _ = job.tx.send(m);
    }
}

fn close(conn: &Connection, session: Option<&str>) {
    if let Some(path) = session {
        let _ = conn.call_method(Some(DEST), path, Some(SESSION), "Close", &());
    }
}
