//! wl-dictate system I/O. No PyO3: `wldictate-py` wraps it for Python and
//! the final `wl-dictate` binary uses it directly.

pub mod audio;
pub mod config_file;
pub mod context;
pub mod hypr;
pub mod kws;
pub mod lexicon_live;
pub mod notify;
pub mod render;
pub mod single_instance;
pub mod vad;
pub mod vkbd;
pub mod wtype;
