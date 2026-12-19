//! Hotkey capture for keys slint never delivers: media, launcher and
//! vendor keys on any laptop or keyboard (ASUS Fn row, ThinkPad call keys,
//! Dell/HP/Lenovo launchers, multimedia keyboards). slint only forwards
//! the basic keys (letters, F1-F24, arrows, ...); everything else is read
//! from the raw winit event here and named the way xkb, Hyprland binds and
//! the XDG GlobalShortcuts portal spell it (`XF86AudioPlay`). A key with
//! no unambiguous keysym falls back to its keycode (`code:NNN`), which
//! Hyprland binds exactly. [IV][CMV]

use slint::winit_030::winit;
use winit::event::{ElementState, KeyEvent};
use winit::keyboard::{Key, NamedKey, NativeKey};
use winit::platform::scancode::PhysicalKeyExtScancode;
use xkeysym::key;

use super::keymap::{Capture, Held, capture_code, capture_keysym};

/// evdev scancode -> xkb keycode (the number `wev` and Hyprland `code:` use).
const XKB_KEYCODE_OFFSET: u32 = 8;

/// What a raw key press means to the capture overlay; `None` when slint
/// delivers the key itself (it would be captured twice otherwise).
pub fn capture_event(event: &KeyEvent, held: Held) -> Option<Capture> {
    if event.state != ElementState::Pressed || event.repeat {
        return None;
    }
    let sym = match &event.logical_key {
        Key::Unidentified(NativeKey::Xkb(sym)) => Some(*sym),
        Key::Named(n) if event.text.is_none() && !slint_delivers(*n) => named_keysym(*n),
        Key::Unidentified(_) => None,
        _ => return None,
    };
    let by_name = sym.map(|s| capture_keysym(s, held));
    match by_name {
        Some(c) if c != Capture::Ignore => Some(c),
        _ => Some(keycode(event).map_or(Capture::Ignore, |code| capture_code(code, held))),
    }
}

/// The xkb keycode of the physical key, when the platform reports one.
fn keycode(event: &KeyEvent) -> Option<u32> {
    event
        .physical_key
        .to_scancode()
        .map(|sc| sc + XKB_KEYCODE_OFFSET)
}

/// Named keys slint maps to a key code of its own (i-slint-common
/// key_codes.rs), plus modifiers: those reach the slint capture path.
fn slint_delivers(n: NamedKey) -> bool {
    use NamedKey as N;
    matches!(
        n,
        N::Alt
            | N::AltGraph
            | N::Control
            | N::Shift
            | N::Super
            | N::Meta
            | N::Hyper
            | N::CapsLock
            | N::NumLock
            | N::Fn
            | N::FnLock
            | N::Symbol
            | N::SymbolLock
            | N::ArrowDown
            | N::ArrowLeft
            | N::ArrowRight
            | N::ArrowUp
            | N::Backspace
            | N::ContextMenu
            | N::Delete
            | N::End
            | N::Enter
            | N::Escape
            | N::Home
            | N::Insert
            | N::PageDown
            | N::PageUp
            | N::Pause
            | N::PrintScreen
            | N::ScrollLock
            | N::Space
            | N::Tab
            | N::F1
            | N::F2
            | N::F3
            | N::F4
            | N::F5
            | N::F6
            | N::F7
            | N::F8
            | N::F9
            | N::F10
            | N::F11
            | N::F12
            | N::F13
            | N::F14
            | N::F15
            | N::F16
            | N::F17
            | N::F18
            | N::F19
            | N::F20
            | N::F21
            | N::F22
            | N::F23
            | N::F24
    )
}

/// The keysym behind a winit named key: the inverse of winit 0.30's
/// `keysym_to_key` (linux xkb keymap.rs), limited to names with exactly one
/// XF86/core keysym. Ambiguous ones (Standby = Sleep | Suspend | Standby,
/// Power, BrowserRefresh, BrowserFavorites, KanaMode, Alphanumeric) are
/// left out on purpose and captured by keycode instead.
/// Generated data table: exempt from the 30-line function gate. [CSD]
fn named_keysym(n: NamedKey) -> Option<u32> {
    Some(match n {
        NamedKey::AllCandidates => key::MultipleCandidate,
        NamedKey::Attn => key::_3270_Attn,
        NamedKey::AudioVolumeDown => key::XF86_AudioLowerVolume,
        NamedKey::AudioVolumeMute => key::XF86_AudioMute,
        NamedKey::AudioVolumeUp => key::XF86_AudioRaiseVolume,
        NamedKey::BrightnessDown => key::XF86_MonBrightnessDown,
        NamedKey::BrightnessUp => key::XF86_MonBrightnessUp,
        NamedKey::BrowserBack => key::XF86_Back,
        NamedKey::BrowserForward => key::XF86_Forward,
        NamedKey::BrowserHome => key::XF86_HomePage,
        NamedKey::BrowserSearch => key::XF86_Search,
        NamedKey::Cancel => key::Cancel,
        NamedKey::Clear => key::Clear,
        NamedKey::Close => key::XF86_Close,
        NamedKey::CodeInput => key::Codeinput,
        NamedKey::Compose => key::Multi_key,
        NamedKey::Convert => key::Henkan_Mode,
        NamedKey::Copy => key::XF86_Copy,
        NamedKey::CrSel => key::_3270_CursorSelect,
        NamedKey::Cut => key::XF86_Cut,
        NamedKey::Eject => key::XF86_Eject,
        NamedKey::EraseEof => key::_3270_EraseEOF,
        NamedKey::ExSel => key::_3270_ExSelect,
        NamedKey::Execute => key::Execute,
        NamedKey::F25 => key::F25,
        NamedKey::F26 => key::F26,
        NamedKey::F27 => key::F27,
        NamedKey::F28 => key::F28,
        NamedKey::F29 => key::F29,
        NamedKey::F30 => key::F30,
        NamedKey::F31 => key::F31,
        NamedKey::F32 => key::F32,
        NamedKey::F33 => key::F33,
        NamedKey::F34 => key::F34,
        NamedKey::F35 => key::F35,
        NamedKey::Find => key::Find,
        NamedKey::GroupFirst => key::ISO_First_Group,
        NamedKey::GroupLast => key::ISO_Last_Group,
        NamedKey::GroupNext => key::ISO_Next_Group,
        NamedKey::GroupPrevious => key::ISO_Prev_Group,
        NamedKey::Hankaku => key::Hankaku,
        NamedKey::Help => key::Help,
        NamedKey::Hibernate => key::XF86_Hibernate,
        NamedKey::Hiragana => key::Hiragana,
        NamedKey::HiraganaKatakana => key::Hiragana_Katakana,
        NamedKey::KanjiMode => key::Kanji,
        NamedKey::LaunchApplication1 => key::XF86_MyComputer,
        NamedKey::LaunchApplication2 => key::XF86_Calculator,
        NamedKey::LaunchCalendar => key::XF86_Calendar,
        NamedKey::LaunchMail => key::XF86_Mail,
        NamedKey::LaunchMediaPlayer => key::XF86_Video,
        NamedKey::LaunchMusicPlayer => key::XF86_Music,
        NamedKey::LaunchPhone => key::XF86_Phone,
        NamedKey::LaunchScreenSaver => key::XF86_ScreenSaver,
        NamedKey::LaunchSpreadsheet => key::XF86_Excel,
        NamedKey::LaunchWebBrowser => key::XF86_WWW,
        NamedKey::LaunchWebCam => key::XF86_WebCam,
        NamedKey::LaunchWordProcessor => key::XF86_Word,
        NamedKey::LogOff => key::XF86_LogOff,
        NamedKey::MailForward => key::XF86_MailForward,
        NamedKey::MailReply => key::XF86_Reply,
        NamedKey::MailSend => key::XF86_Send,
        NamedKey::MediaAudioTrack => key::XF86_AudioCycleTrack,
        NamedKey::MediaFastForward => key::XF86_AudioForward,
        NamedKey::MediaPause => key::XF86_AudioPause,
        NamedKey::MediaPlay => key::XF86_AudioPlay,
        NamedKey::MediaRecord => key::XF86_AudioRecord,
        NamedKey::MediaRewind => key::XF86_AudioRewind,
        NamedKey::MediaStop => key::XF86_AudioStop,
        NamedKey::MediaTrackNext => key::XF86_AudioNext,
        NamedKey::MediaTrackPrevious => key::XF86_AudioPrev,
        NamedKey::ModeChange => key::Mode_switch,
        NamedKey::New => key::XF86_New,
        NamedKey::NonConvert => key::Muhenkan,
        NamedKey::Open => key::XF86_Open,
        NamedKey::Paste => key::XF86_Paste,
        NamedKey::Play => key::_3270_Play,
        NamedKey::PreviousCandidate => key::PreviousCandidate,
        NamedKey::RandomToggle => key::XF86_AudioRandomPlay,
        NamedKey::Redo => key::Redo,
        NamedKey::Romaji => key::Romaji,
        NamedKey::Save => key::XF86_Save,
        NamedKey::Select => key::Select,
        NamedKey::SingleCandidate => key::SingleCandidate,
        NamedKey::SpellCheck => key::XF86_Spell,
        NamedKey::SplitScreenToggle => key::XF86_SplitScreen,
        NamedKey::Subtitle => key::XF86_Subtitle,
        NamedKey::Undo => key::Undo,
        NamedKey::VideoModeNext => key::XF86_Next_VMode,
        NamedKey::WakeUp => key::XF86_WakeUp,
        NamedKey::Zenkaku => key::Zenkaku,
        NamedKey::ZenkakuHankaku => key::Zenkaku_Hankaku,
        NamedKey::ZoomIn => key::XF86_ZoomIn,
        NamedKey::ZoomOut => key::XF86_ZoomOut,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_and_launcher_keys_have_xkb_names() {
        for (n, want) in [
            (NamedKey::MediaPlay, "XF86AudioPlay"),
            (NamedKey::AudioVolumeMute, "XF86AudioMute"),
            (NamedKey::BrightnessUp, "XF86MonBrightnessUp"),
            (NamedKey::LaunchApplication1, "XF86MyComputer"),
            (NamedKey::LaunchApplication2, "XF86Calculator"),
            (NamedKey::LaunchMail, "XF86Mail"),
            (NamedKey::F35, "F35"),
        ] {
            let sym = named_keysym(n).unwrap();
            assert_eq!(
                super::super::keymap::keysym_name(sym).as_deref(),
                Some(want),
                "{n:?}"
            );
        }
    }

    #[test]
    fn ambiguous_and_slint_keys_have_no_table_entry() {
        for n in [NamedKey::Standby, NamedKey::Power, NamedKey::BrowserRefresh] {
            assert_eq!(named_keysym(n), None, "{n:?}");
        }
        for n in [
            NamedKey::Escape,
            NamedKey::F1,
            NamedKey::Pause,
            NamedKey::Space,
        ] {
            assert!(slint_delivers(n));
            assert_eq!(named_keysym(n), None, "{n:?}");
        }
    }
}
