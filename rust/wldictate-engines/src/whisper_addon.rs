//! Where `libwlwhisper.so` comes from: an installed `whisper-cpp-*`
//! add-on, or one installed from a local archive built by
//! `utils/build_whisper_addon.sh` (`WLD_WHISPER_ADDON_ARCHIVE`).
//!
//! The archive's `<archive>.pin` sidecar (written by the build script)
//! carries the sha256 of the archive and of the library inside it; both are
//! checked before anything is installed, exactly as for a hosted add-on.

use std::path::Path;

use crate::addons::{AddOn, Pin};

/// Local archive to install the library from.
pub const ARCHIVE_ENV: &str = "WLD_WHISPER_ADDON_ARCHIVE";
/// Add-on name (`whisper-cpp-<version>/`; see `whisper_cpp::locate_lib`).
const NAME: &str = "whisper-cpp";
/// The library's name inside the archive.
const MEMBER: &str = "libwlwhisper.so";

/// The hosted add-on.
///
/// TODO(owner): not verified: no hosted asset; owner must publish the
/// archive from `utils/build_whisper_addon.sh` and pin its `.pin` values
/// here (url, archive sha256 + size, library sha256, version). Until then
/// the library comes from `WLD_WHISPER_LIB`, an add-on folder put in place by
/// hand, or `ARCHIVE_ENV`.
pub fn hosted() -> Option<AddOn> {
    None
}

/// `key=value` lines of a `.pin` sidecar.
fn field<'a>(pin: &'a str, key: &str) -> Result<&'a str, String> {
    pin.lines()
        .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("missing '{key}' in the .pin file"))
}

/// The add-on described by `archive` and its `.pin` sidecar.
pub fn from_archive(archive: &Path) -> Result<AddOn, String> {
    let archive = archive
        .canonicalize()
        .map_err(|e| format!("{}: {e}", archive.display()))?;
    let sidecar = format!("{}.pin", archive.display());
    let pin = std::fs::read_to_string(&sidecar).map_err(|e| {
        format!("{sidecar}: {e} (it is written next to the archive by the build script)")
    })?;
    let version = field(&pin, "version")?;
    let safe = |c: char| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_';
    if !version.chars().all(safe) {
        return Err(format!("{sidecar}: unsupported version '{version}'"));
    }
    let size = field(&pin, "archive_size")?
        .parse::<u64>()
        .map_err(|e| format!("{sidecar}: archive_size: {e}"))?;
    Ok(AddOn {
        name: NAME.into(),
        version: version.into(),
        pins: vec![Pin {
            url: format!("file://{}", archive.display()),
            sha256: field(&pin, "archive_sha256")?.into(),
            size,
        }],
        members: vec![(MEMBER.into(), field(&pin, "lib_sha256")?.into())],
    })
}

/// The add-on to install when no library is present: the local archive if
/// `ARCHIVE_ENV` is set, else the hosted one (None while unpublished).
pub fn source() -> Result<Option<AddOn>, String> {
    match std::env::var_os(ARCHIVE_ENV).filter(|v| !v.is_empty()) {
        Some(p) => from_archive(Path::new(&p)).map(Some),
        None => Ok(hosted()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("wld-wa-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn archive_with_sidecar_becomes_an_addon() {
        let d = tmp("ok");
        let a = d.join("w.tar.gz");
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(
            format!("{}.pin", a.display()),
            "name=w\nversion=f7502dca-cuda13\narchive_sha256=aa\narchive_size=12\nlib_sha256=bb\n",
        )
        .unwrap();
        let addon = from_archive(&a).unwrap();
        assert_eq!(
            (addon.name.as_str(), addon.version.as_str()),
            (NAME, "f7502dca-cuda13")
        );
        assert!(addon.pins[0].url.starts_with("file:///"));
        assert_eq!(addon.members, vec![(MEMBER.to_owned(), "bb".to_owned())]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn missing_sidecar_or_field_is_an_error() {
        let d = tmp("bad");
        let a = d.join("w.tar.gz");
        std::fs::write(&a, b"x").unwrap();
        assert!(from_archive(&a).unwrap_err().contains(".pin"));
        std::fs::write(format!("{}.pin", a.display()), "version=../x\n").unwrap();
        assert!(from_archive(&a).is_err());
        std::fs::write(format!("{}.pin", a.display()), "archive_size=1\n").unwrap();
        assert!(from_archive(&a).unwrap_err().contains("version"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn nothing_hosted_yet() {
        assert!(hosted().is_none());
    }
}
