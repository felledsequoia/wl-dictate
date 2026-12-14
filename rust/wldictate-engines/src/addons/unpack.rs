//! Unpack one download into the work dir: named members of a `.tar.gz` or
//! a wheel (sha256-checked, flat), or a whole wheel into `site/`.

use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use super::fetch::sha256_file;
use super::{AddOn, Error};

/// Unpack `path` into `work`. `Ok(false)`: no archive, keep it as-is.
pub fn unpack(addon: &AddOn, path: &Path, work: &Path) -> Result<bool, Error> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    if name.ends_with(".tar.gz") {
        unpack_tar(addon, path, work, &name)?;
        return Ok(true);
    }
    let Ok(mut zip) = zip::ZipArchive::new(File::open(path)?) else {
        return Ok(false);
    };
    if addon.members.is_empty() {
        extract_all(&mut zip, &work.join("site"))?;
        return Ok(true);
    }
    for (member, expected) in &addon.members {
        let mut src = zip
            .by_name(member)
            .map_err(|_| Error::AddOn(format!("{member}: not a file in {name}")))?;
        write_member(&mut src, work, member, expected)?;
    }
    Ok(true)
}

fn unpack_tar(addon: &AddOn, path: &Path, work: &Path, name: &str) -> Result<(), Error> {
    let gz = flate2::read::GzDecoder::new(io::BufReader::new(File::open(path)?));
    let mut tar = tar::Archive::new(gz);
    let mut found = vec![false; addon.members.len()];
    for entry in tar.entries()? {
        let mut entry = entry?;
        let entry_name = entry.path()?.to_string_lossy().into_owned();
        // A later entry of the same name wins, as tarfile's getmember().
        for (i, (member, _)) in addon.members.iter().enumerate() {
            if *member == entry_name {
                found[i] = entry.header().entry_type().is_file();
                if found[i] {
                    let target = work.join(base_name(member));
                    io::copy(&mut entry, &mut File::create(&target)?)?;
                }
            }
        }
    }
    for (i, (member, expected)) in addon.members.iter().enumerate() {
        if !found[i] {
            return Err(Error::AddOn(format!("{member}: not a file in {name}")));
        }
        check_member(&work.join(base_name(member)), member, expected)?;
    }
    Ok(())
}

fn base_name(member: &str) -> &str {
    member.rsplit('/').next().unwrap_or(member)
}

fn write_member(
    src: &mut dyn Read,
    work: &Path,
    member: &str,
    expected: &str,
) -> Result<(), Error> {
    let target = work.join(base_name(member));
    io::copy(src, &mut File::create(&target)?)?;
    check_member(&target, member, expected)
}

fn check_member(target: &Path, member: &str, expected: &str) -> Result<(), Error> {
    if sha256_file(target)? != expected {
        return Err(Error::AddOn(format!(
            "{member}: sha256 mismatch after unpack"
        )));
    }
    fs::set_permissions(target, fs::Permissions::from_mode(0o755))?;
    Ok(())
}

/// Where `name` lands under `dest`, or None when it would land outside
/// (`(dest / name).resolve()` on a fresh dir: lexical).
pub fn inside(dest: &Path, name: &str) -> Option<PathBuf> {
    let mut parts: Vec<&std::ffi::OsStr> = Vec::new();
    for c in Path::new(name).components() {
        match c {
            Component::Normal(p) => parts.push(p),
            Component::CurDir => {}
            Component::ParentDir => {
                parts.pop()?;
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(parts.iter().fold(dest.to_path_buf(), |p, c| p.join(c)))
}

/// Extract every member, refusing any that would land outside `dest`;
/// apply the Unix mode bits wheels carry for `.so` files.
fn extract_all<R: Read + io::Seek>(zip: &mut zip::ZipArchive<R>, dest: &Path) -> Result<(), Error> {
    let mut targets = Vec::with_capacity(zip.len());
    for i in 0..zip.len() {
        let file = zip.by_index(i)?;
        let name = file.name()?.into_owned();
        let target = inside(dest, &name)
            .ok_or_else(|| Error::AddOn(format!("unsafe path in wheel: {name}")))?;
        targets.push((
            target,
            name.ends_with('/'),
            (file.external_attributes() >> 16) & 0o777,
        ));
    }
    for (i, (target, is_dir, _)) in targets.iter().enumerate() {
        if *is_dir {
            fs::create_dir_all(target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        io::copy(&mut zip.by_index(i)?, &mut File::create(target)?)?;
    }
    for (target, _, mode) in &targets {
        if *mode != 0 {
            fs::set_permissions(target, fs::Permissions::from_mode(*mode))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_safety() {
        let d = Path::new("/d");
        assert_eq!(inside(d, "a/b.py"), Some("/d/a/b.py".into()));
        assert_eq!(inside(d, "a/../b"), Some("/d/b".into()));
        assert_eq!(inside(d, "./a/"), Some("/d/a".into()));
        assert_eq!(inside(d, "../evil.py"), None);
        assert_eq!(inside(d, "a/../../x"), None);
        assert_eq!(inside(d, "/etc/passwd"), None);
    }
}
