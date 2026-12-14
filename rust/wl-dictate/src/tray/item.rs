//! The StatusNotifierItem (`ksni`): icon, tooltip, left click, and the
//! [`menu`](super::menu) entries converted to dbusmenu items. Menu clicks
//! only send a [`Msg`]; the app thread does the work.

use std::sync::mpsc::Sender;

use ksni::menu::{CheckmarkItem, MenuItem, RadioGroup, RadioItem, StandardItem, SubMenu};
use ksni::{Icon, ToolTip, Tray};

use super::core::Mode;
use super::menu::{Action, Entry};
use super::msg::Msg;

const ICON_ON: &[u8] = include_bytes!("../../../../mic-on.png");
const ICON_OFF: &[u8] = include_bytes!("../../../../mic-off.png");

/// PNG (RGBA8) to a StatusNotifierItem pixmap (ARGB32, network order).
fn pixmap(png_bytes: &[u8]) -> Option<Icon> {
    let mut reader = png::Decoder::new(png_bytes).read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return None;
    }
    let data = buf[..info.buffer_size()]
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[3], p[0], p[1], p[2]])
        .collect();
    Some(Icon {
        width: info.width as i32,
        height: info.height as i32,
        data,
    })
}

pub struct TrayItem {
    tx: Sender<Msg>,
    pub entries: Vec<Entry>,
    pub tooltip: String,
    pub active: bool,
}

impl TrayItem {
    pub fn new(tx: Sender<Msg>) -> Self {
        Self {
            tx,
            entries: vec![],
            tooltip: "Dictation".into(),
            active: false,
        }
    }
}

fn send(tx: &Sender<Msg>, action: Action) {
    // The app thread only goes away at shutdown.
    let _ = tx.send(Msg::Action(action));
}

fn std_item(label: &str, icon: &str, enabled: bool, action: Option<Action>) -> MenuItem<TrayItem> {
    MenuItem::Standard(StandardItem {
        label: label.into(),
        icon_name: icon.into(),
        enabled,
        activate: Box::new(move |t: &mut TrayItem| {
            if let Some(a) = action.clone() {
                send(&t.tx, a);
            }
        }),
        ..Default::default()
    })
}

fn radio(options: &[(String, Action)], selected: Option<usize>) -> MenuItem<TrayItem> {
    let actions: Vec<Action> = options.iter().map(|(_, a)| a.clone()).collect();
    MenuItem::RadioGroup(RadioGroup {
        // Out of range: no option shows as selected.
        selected: selected.unwrap_or(usize::MAX),
        select: Box::new(move |t: &mut TrayItem, i| {
            if let Some(a) = actions.get(i) {
                send(&t.tx, a.clone());
            }
        }),
        options: options
            .iter()
            .map(|(label, _)| RadioItem {
                label: label.clone(),
                ..Default::default()
            })
            .collect(),
    })
}

fn convert(entry: &Entry) -> MenuItem<TrayItem> {
    match entry {
        Entry::Item {
            label,
            icon,
            enabled,
            action,
        } => std_item(label, icon, *enabled, action.clone()),
        Entry::Check {
            label,
            icon,
            checked,
            on,
            off,
        } => {
            let action = if *checked { off.clone() } else { on.clone() };
            MenuItem::Checkmark(CheckmarkItem {
                label: label.clone(),
                icon_name: (*icon).into(),
                checked: *checked,
                activate: Box::new(move |t: &mut TrayItem| send(&t.tx, action.clone())),
                ..Default::default()
            })
        }
        Entry::Radio { options, selected } => radio(options, *selected),
        Entry::Sub { label, icon, items } => MenuItem::SubMenu(SubMenu {
            label: label.clone(),
            icon_name: (*icon).into(),
            submenu: items.iter().map(convert).collect(),
            ..Default::default()
        }),
        Entry::Sep => MenuItem::Separator,
    }
}

impl Tray for TrayItem {
    fn id(&self) -> String {
        "wl-dictate".into()
    }

    fn title(&self) -> String {
        "wl-dictate".into()
    }

    fn icon_pixmap(&self) -> Vec<Icon> {
        pixmap(if self.active { ICON_ON } else { ICON_OFF })
            .into_iter()
            .collect()
    }

    fn tool_tip(&self) -> ToolTip {
        ToolTip {
            title: self.tooltip.clone(),
            ..Default::default()
        }
    }

    /// Left click: toggle standard dictation (`on_icon_click`).
    fn activate(&mut self, _x: i32, _y: i32) {
        send(&self.tx, Action::Toggle(Mode::Standard));
    }

    fn menu(&self) -> Vec<MenuItem<Self>> {
        self.entries.iter().map(convert).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_icons_decode_to_argb() {
        for bytes in [ICON_ON, ICON_OFF] {
            let icon = pixmap(bytes).expect("rgba png");
            assert_eq!((icon.width, icon.height), (24, 24));
            assert_eq!(icon.data.len(), 24 * 24 * 4);
        }
    }
}
