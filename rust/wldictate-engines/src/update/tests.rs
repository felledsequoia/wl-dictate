use super::*;
use serde_json::json;

const SHA: &str = "0a5e345a28532ad84c987020b4e4b1cf6c342cca4a224c3ef623e1dfab723388";

fn reply(tag: &str, digest: Value, url: &str) -> Map<String, Value> {
    let v = json!({"tag_name": tag, "assets": [{
        "name": "wl-dictate", "size": 5, "digest": digest, "browser_download_url": url,
    }]});
    v.as_object().unwrap().clone()
}

fn good(tag: &str) -> Map<String, Value> {
    let url = format!("{ASSET_PREFIX}{tag}/wl-dictate");
    reply(tag, json!(format!("sha256:{SHA}")), &url)
}

#[test]
fn versions_compare_as_numbers() {
    assert_eq!(parse_version("v2.10.0"), Some([2, 10, 0]));
    assert!(parse_version("2.10.0") > parse_version("2.9.9"));
    for bad in ["", "2.3", "2.3.1.4", "2.3.1-rc1", "vv2.3.1", "2.+3.1"] {
        assert_eq!(parse_version(bad), None, "{bad}");
    }
}

#[test]
fn only_a_newer_release_counts() {
    let get = |tag, cur| parse(&good(tag), cur, ASSET_PREFIX);
    assert_eq!(get("v2.3.1", "2.3.1"), Ok(None));
    assert_eq!(get("v2.3.0", "2.3.1"), Ok(None));
    let new = get("v2.10.0", "2.9.0").unwrap().unwrap();
    assert_eq!(
        (new.version.as_str(), new.main.sha256.as_str()),
        ("2.10.0", SHA)
    );
    assert!(get("nightly", "2.3.1").is_err());
}

#[test]
fn unchecked_or_foreign_downloads_are_refused() {
    let ours = format!("{ASSET_PREFIX}v9.0.0/wl-dictate");
    let sha = json!(format!("sha256:{SHA}"));
    let get = |d, u: &str| parse(&reply("v9.0.0", d, u), "2.3.1", ASSET_PREFIX);
    assert!(get(sha.clone(), &ours).is_ok());
    assert!(get(Value::Null, &ours).is_err());
    assert!(get(json!("sha256:abc"), &ours).is_err());
    assert!(get(sha, "https://example.com/wl-dictate").is_err());
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `bin/` with an installed pair, `src/` with a "release" of shell scripts.
fn setup(tag: &str, script: &str) -> (Dir, PathBuf, Release) {
    let root = std::env::temp_dir().join(format!("wld-update-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    for d in ["bin", "src"] {
        fs::create_dir_all(root.join(d)).unwrap();
    }
    fs::write(root.join("bin/wl-dictate"), "old").unwrap();
    fs::write(root.join("bin/wl-dictate-toggle"), "old toggle").unwrap();
    fs::write(root.join("src/wl-dictate"), script).unwrap();
    fs::write(root.join("src/wl-dictate-toggle"), "new toggle").unwrap();
    let pin = |name: &str| {
        let p = root.join("src").join(name);
        Pin {
            url: format!("file://{}", p.display()),
            sha256: fetch::sha256_file(&p).unwrap(),
            size: fs::metadata(&p).unwrap().len(),
        }
    };
    let release = Release {
        version: "9.0.0".into(),
        main: pin("wl-dictate"),
        toggle: Some(pin("wl-dictate-toggle")),
    };
    let exe = root.join("bin/wl-dictate");
    (Dir(root), exe, release)
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    v.sort();
    v
}

const GOOD: &str = "#!/bin/sh\necho wl-dictate 9.0.0\n";

#[test]
fn stage_then_install_swaps_both_and_keeps_the_old_ones() {
    let (_dir, exe, release) = setup("ok", GOOD);
    let staged = stage(&release, &exe).unwrap();
    assert_eq!(fs::read_to_string(&exe).unwrap(), "old"); // not yet
    staged.install().unwrap();
    assert_eq!(fs::read_to_string(&exe).unwrap(), GOOD);
    assert_eq!(
        fs::metadata(&exe).unwrap().permissions().mode() & 0o777,
        EXE_MODE
    );
    assert_eq!(fs::read_to_string(previous_path(&exe)).unwrap(), "old");
    let toggle = exe.with_file_name(TOGGLE);
    assert_eq!(fs::read_to_string(toggle).unwrap(), "new toggle");
    let left = names(exe.parent().unwrap());
    let want = [
        "wl-dictate",
        "wl-dictate-toggle",
        "wl-dictate-toggle.previous",
        "wl-dictate.previous",
    ];
    assert_eq!(left, want);
}

#[test]
fn a_bad_download_changes_nothing() {
    let cases = [
        ("crash", "#!/bin/sh\nexit 127\n", "does not run here"),
        (
            "wrong",
            "#!/bin/sh\necho wl-dictate 1.0.0\n",
            "calls itself",
        ),
    ];
    for (tag, script, why) in cases {
        let (_dir, exe, release) = setup(tag, script);
        let err = stage(&release, &exe).unwrap_err();
        assert!(err.contains(why), "{err}");
        assert_eq!(fs::read_to_string(&exe).unwrap(), "old");
        assert_eq!(
            names(exe.parent().unwrap()),
            ["wl-dictate", "wl-dictate-toggle"]
        );
    }
    let (_dir, exe, mut release) = setup("sha", GOOD);
    release.main.sha256 = SHA.into();
    assert!(
        stage(&release, &exe)
            .unwrap_err()
            .contains("sha256 mismatch")
    );
    assert_eq!(
        names(exe.parent().unwrap()),
        ["wl-dictate", "wl-dictate-toggle"]
    );
}

#[test]
fn no_toggle_installed_means_none_is_added() {
    let (_dir, exe, release) = setup("solo", GOOD);
    fs::remove_file(exe.with_file_name(TOGGLE)).unwrap();
    stage(&release, &exe).unwrap().install().unwrap();
    assert_eq!(
        names(exe.parent().unwrap()),
        ["wl-dictate", "wl-dictate.previous"]
    );
}
