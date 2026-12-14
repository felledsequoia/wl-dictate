//! A mock `org.freedesktop.portal.Desktop` on a PRIVATE session bus, and the
//! real backend against it. Ignored: it must run inside
//! `dbus-run-session`, and refuses to start without `WLD_PRIVATE_BUS=1`
//! (it claims the portal's bus name, which must never be your real bus):
//!
//! `dbus-run-session -- env WLD_PRIVATE_BUS=1 XDG_DATA_HOME=$(mktemp -d) cargo test -p wl-dictate mock_portal -- --ignored`
//!
//! The backend writes a desktop entry under `XDG_DATA_HOME`, so that must
//! point at a throwaway dir too.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wldictate_core::hotkey::KeySpec;
use zbus::blocking::{Connection, connection::Builder};
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Value};

use super::*;
use crate::tray::binds::HotkeyMode;

const OBJECT: &str = "/org/freedesktop/portal/desktop";
const SHORTCUTS: &str = "org.freedesktop.portal.GlobalShortcuts";
const WAIT: Duration = Duration::from_secs(5);

type Log = Arc<Mutex<Vec<String>>>;

struct Mock {
    log: Log,
    conn: Connection,
}

struct Session {
    path: String,
    log: Log,
}

#[zbus::interface(name = "org.freedesktop.portal.Session")]
impl Session {
    fn close(&self) {
        self.log
            .lock()
            .unwrap()
            .push(format!("close:{}", self.path));
    }
}

fn token(opts: &HashMap<String, OwnedValue>, key: &str) -> String {
    String::try_from(opts[key].try_clone().unwrap()).unwrap()
}

fn sender_part(hdr: &zbus::message::Header<'_>) -> String {
    let s = hdr.sender().unwrap().to_string();
    s.trim_start_matches(':').replace('.', "_")
}

impl Mock {
    /// Answer on the request object after the call returned, like a portal.
    fn respond(
        &self,
        request: String,
        results: HashMap<&'static str, Value<'static>>,
        pre: impl FnOnce() + Send + 'static,
    ) {
        let conn = self.conn.clone();
        std::thread::spawn(move || {
            pre();
            std::thread::sleep(Duration::from_millis(50));
            let body = (0u32, results);
            let _ = conn.emit_signal(
                None::<&str>,
                request.as_str(),
                "org.freedesktop.portal.Request",
                "Response",
                &body,
            );
        });
    }
}

struct Portal(Arc<Mock>);

#[zbus::interface(name = "org.freedesktop.portal.GlobalShortcuts")]
impl Portal {
    #[zbus(property, name = "version")]
    fn version(&self) -> u32 {
        1
    }

    fn create_session(
        &self,
        options: HashMap<String, OwnedValue>,
        #[zbus(header)] hdr: zbus::message::Header<'_>,
    ) -> OwnedObjectPath {
        let who = sender_part(&hdr);
        let request = format!("{OBJECT}/request/{who}/{}", token(&options, "handle_token"));
        let session = format!(
            "{OBJECT}/session/{who}/{}",
            token(&options, "session_handle_token")
        );
        self.0.log.lock().unwrap().push(format!("create:{session}"));
        let (conn, log, path) = (self.0.conn.clone(), self.0.log.clone(), session.clone());
        let pre = move || {
            let obj = Session { path, log };
            conn.object_server().at(obj.path.clone(), obj).unwrap();
        };
        let results = HashMap::from([("session_handle", Value::from(session))]);
        self.0.respond(request.clone(), results, pre);
        OwnedObjectPath::try_from(request).unwrap()
    }

    fn bind_shortcuts(
        &self,
        session: OwnedObjectPath,
        shortcuts: Vec<(String, HashMap<String, OwnedValue>)>,
        _parent: String,
        options: HashMap<String, OwnedValue>,
        #[zbus(header)] hdr: zbus::message::Header<'_>,
    ) -> OwnedObjectPath {
        let request = format!(
            "{OBJECT}/request/{}/{}",
            sender_part(&hdr),
            token(&options, "handle_token")
        );
        let mut accepted: Vec<(String, HashMap<String, Value<'static>>)> = Vec::new();
        for (id, props) in &shortcuts {
            let want = token(props, "preferred_trigger");
            let desc = token(props, "description");
            self.0
                .log
                .lock()
                .unwrap()
                .push(format!("bind:{session}:{id}={want}|{desc}"));
            // The "user" accepts everything but shows it in other words.
            let shown = HashMap::from([(
                "trigger_description".to_owned(),
                Value::from(format!("[{want}]")),
            )]);
            accepted.push((id.clone(), shown));
        }
        let results = HashMap::from([("shortcuts", Value::new(accepted))]);
        self.0.respond(request.clone(), results, || {});
        OwnedObjectPath::try_from(request).unwrap()
    }
}

struct Registry(Arc<Mock>);

#[zbus::interface(name = "org.freedesktop.host.portal.Registry")]
impl Registry {
    fn register(&self, app_id: String, _options: HashMap<String, OwnedValue>) {
        self.0
            .log
            .lock()
            .unwrap()
            .push(format!("register:{app_id}"));
    }
}

fn start_mock() -> Arc<Mock> {
    let conn = Builder::session()
        .unwrap()
        .name("org.freedesktop.portal.Desktop")
        .unwrap()
        .build()
        .unwrap();
    let mock = Arc::new(Mock {
        log: Log::default(),
        conn,
    });
    let server = mock.conn.object_server();
    server.at(OBJECT, Portal(mock.clone())).unwrap();
    server.at(OBJECT, Registry(mock.clone())).unwrap();
    drop(server);
    mock
}

impl Mock {
    fn signal(&self, member: &str, session: &str, id: &str) {
        let body = (
            ObjectPath::try_from(session).unwrap(),
            id,
            1u64,
            HashMap::<&str, Value>::new(),
        );
        self.conn
            .emit_signal(None::<&str>, OBJECT, SHORTCUTS, member, &body)
            .unwrap();
    }

    fn find(&self, prefix: &str) -> Vec<String> {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|l| l.starts_with(prefix))
            .cloned()
            .collect()
    }

    fn wait_for(&self, prefix: &str, n: usize) -> Vec<String> {
        let end = Instant::now() + WAIT;
        while Instant::now() < end {
            let hits = self.find(prefix);
            if hits.len() >= n {
                return hits;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("no {n}x {prefix:?} in {:?}", self.log.lock().unwrap());
    }
}

fn bind(id: &'static str, key: &str, mode: HotkeyMode) -> Bind {
    Bind {
        id,
        trigger: KeySpec::parse(key).unwrap(),
        mode,
    }
}

fn next_verb(rx: &Receiver<Msg>) -> String {
    match rx.recv_timeout(WAIT).expect("a tray message") {
        Msg::Verb(v) => v,
        other => panic!("expected a verb, got {other:?}"),
    }
}

fn bound(rx: &Receiver<Msg>) -> (Vec<Bind>, ApplyReport) {
    match rx.recv_timeout(WAIT).expect("HotkeysBound") {
        Msg::HotkeysBound(b, r) => (b, r.expect("bound")),
        other => panic!("expected HotkeysBound, got {other:?}"),
    }
}

#[test]
#[ignore = "needs a private bus: dbus-run-session -- env WLD_PRIVATE_BUS=1 cargo test ... --ignored"]
fn mock_portal_end_to_end() {
    assert_eq!(
        std::env::var("WLD_PRIVATE_BUS").as_deref(),
        Ok("1"),
        "private bus only"
    );
    let data = std::env::var("XDG_DATA_HOME").unwrap_or_default();
    assert!(
        data.starts_with("/tmp/"),
        "XDG_DATA_HOME must be a temp dir"
    );
    let mock = start_mock();
    assert!(available(), "mock exposes GlobalShortcuts");
    let (tx, rx) = channel();
    let mut backend = PortalBackend::new(tx);

    let first = [
        bind("dictation", "Ctrl+Alt+F", HotkeyMode::Toggle),
        bind("contextual", "Pause", HotkeyMode::Hold),
    ];
    let pending = backend.apply(&first).unwrap();
    assert_eq!(pending.pending.as_deref(), Some(CONFIRM_NOTICE));
    let (_, report) = bound(&rx);
    assert_eq!(report.bound, ["dictation", "contextual"]);
    assert_eq!(
        report.shown,
        [
            ("dictation", "[CTRL+ALT+F]".to_owned()),
            ("contextual", "[Pause]".to_owned())
        ]
    );
    assert_eq!(mock.find("register:"), ["register:wl-dictate"]);
    let creates = mock.wait_for("create:", 1);
    let session1 = creates[0].trim_start_matches("create:").to_owned();
    let binds = mock.find("bind:");
    assert!(binds.contains(&format!(
        "bind:{session1}:dictation=CTRL+ALT+F|wl-dictate: toggle dictation"
    )));
    assert!(binds.contains(&format!(
        "bind:{session1}:contextual=Pause|wl-dictate: contextual push-to-talk"
    )));

    mock.signal("Activated", &session1, "dictation");
    assert_eq!(next_verb(&rx), "toggle");
    mock.signal("Deactivated", &session1, "dictation"); // toggle: ignored
    mock.signal("Activated", &session1, "contextual");
    assert_eq!(next_verb(&rx), "hold-start-contextual");
    mock.signal("Deactivated", &session1, "contextual");
    assert_eq!(next_verb(&rx), "hold-stop");

    // A press during key capture is dropped; later ones count again.
    assert!(backend.set_muted(true));
    mock.signal("Activated", &session1, "dictation");
    std::thread::sleep(Duration::from_millis(200));
    backend.set_muted(false);
    mock.signal("Activated", &session1, "dictation");
    assert_eq!(next_verb(&rx), "toggle");

    // Same keys again: no new session, the known answer comes back.
    let again = backend.apply(&first).unwrap();
    assert_eq!(again.shown, report.shown);
    assert_eq!(mock.find("create:").len(), 1);

    // Changed keys: the old session is closed, a new one is bound.
    let second = [bind("dictation", "F9", HotkeyMode::Hold)];
    backend.apply(&second).unwrap();
    mock.wait_for(&format!("close:{session1}"), 1);
    let (b, report) = bound(&rx);
    assert_eq!(b, second);
    assert_eq!(report.shown, [("dictation", "[F9]".to_owned())]);
    let creates = mock.wait_for("create:", 2);
    let session2 = creates[1].trim_start_matches("create:").to_owned();
    assert_ne!(session1, session2);
    mock.signal("Activated", &session1, "dictation"); // the dead session
    mock.signal("Activated", &session2, "dictation");
    assert_eq!(next_verb(&rx), "hold-start");

    backend.clear();
    mock.wait_for(&format!("close:{session2}"), 1);
    let entry = std::path::Path::new(&data).join("applications/wl-dictate.desktop");
    assert!(entry.exists(), "the app's desktop entry was written");
}
