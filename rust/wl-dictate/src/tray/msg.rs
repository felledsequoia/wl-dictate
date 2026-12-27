//! Everything that wakes the app thread: one channel, many senders.

use wldictate_core::ipc::Event;

use super::menu::Action;

#[derive(Debug)]
pub enum Msg {
    /// A parsed line from worker `serial`'s stdout.
    Event(u64, Event),
    /// Worker `serial` ended with this exit code (`-N` for signal N).
    Exit(u64, i32),
    /// A verb on the toggle socket.
    Verb(String),
    /// A menu or icon click.
    Action(Action),
    /// A helper window (`--settings`, `--wordfix-dialog`) ended.
    ChildExited(Child),
    /// A helper window reported a save while still open.
    ChildSaved,
    /// Hyprland reloaded its config (our runtime binds are gone).
    ConfigReloaded,
    /// The desktop's shortcuts portal answered for these binds (what it
    /// really bound, or why not).
    HotkeysBound(
        Vec<super::binds::Bind>,
        Result<super::binds::ApplyReport, String>,
    ),
    /// The settings window started / finished capturing a hotkey.
    HotkeyCapture(bool),
    /// The update thread finished.
    Update(super::update::News),
    /// SIGINT / SIGTERM.
    Signal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Child {
    Settings,
    WordFix,
}
