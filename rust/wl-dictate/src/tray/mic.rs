//! Input device handling (`reload_devices`, `_resolve_start_device`,
//! `set_input_device`) on `wldictate_io::audio` (PortAudio, same indices as
//! `--devices`).

use wldictate_core::config::raw::{Map, Raw};
use wldictate_io::audio::pa::{self, DeviceInfo};
use wldictate_io::audio::{list_inputs, resolve_name};

use super::menu::Device;
use super::schema::set_path;
use super::view;

pub const NO_DEVICE: &str = "No working input device is available.";
pub const FELL_BACK: &str = "Saved microphone disappeared; switched to the default input.";

pub fn devices() -> Vec<Device> {
    list_inputs()
}

/// `sd.query_devices(idx, "input")`, None when it is not an input.
pub fn input_info(idx: i32) -> Option<DeviceInfo> {
    pa::input_device(Some(idx)).ok()
}

/// Store the device in the config (`input_device` + `input_device_name`).
pub fn remember(cfg: &mut Map, idx: Option<i32>, name: Option<&str>) {
    set_path(
        cfg,
        "input_device",
        idx.map_or(Raw::None, |i| Raw::Int(i.into())),
    );
    set_path(cfg, "input_device_name", name.map_or(Raw::None, Raw::str));
}

/// A device ready for `start`: index, name, and a notice for the user.
pub struct Resolved {
    pub idx: i32,
    pub name: String,
    pub notice: Option<&'static str>,
}

/// The saved *name* is authoritative: Pulse/PipeWire indices shift as
/// streams come and go, so a bare index can silently point at another
/// microphone. Updates `cfg` when the saved pick changed; the bool says
/// the config must be saved.
pub fn resolve_start_device(cfg: &mut Map) -> (Result<Resolved, &'static str>, bool) {
    let mut idx = view::device(cfg);
    let name = Some(view::text(cfg, "input_device_name")).filter(|n| !n.is_empty());
    let mut info = idx.and_then(input_info);
    if name.is_some_and(|n| info.as_ref().is_none_or(|i| i.name != n)) {
        let found = name.and_then(|n| resolve_name(n).ok().flatten());
        idx = found.or(idx);
        info = found.and_then(input_info);
    }
    if let (Some(i), Some(info)) = (idx, info) {
        let changed = idx != view::device(cfg) || name.is_none();
        if changed {
            remember(cfg, Some(i), Some(&info.name));
        }
        return (
            Ok(Resolved {
                idx: i,
                name: info.name,
                notice: None,
            }),
            changed,
        );
    }
    let default = pa::input_index(None).ok();
    match default.and_then(|d| input_info(d).map(|i| (d, i))) {
        None => {
            remember(cfg, None, None);
            (Err(NO_DEVICE), true)
        }
        Some((d, info)) => {
            remember(cfg, Some(d), Some(&info.name));
            (
                Ok(Resolved {
                    idx: d,
                    name: info.name,
                    notice: Some(FELL_BACK),
                }),
                true,
            )
        }
    }
}
