//! Hugging Face Hub snapshots in the `huggingface_hub` cache layout
//! (`models--org--name/{refs,blobs,snapshots}`), so the Rust and Python
//! programs share one copy of each model. Public repos only: no token is
//! read or sent.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use ureq::Agent;

use crate::http;

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
pub const DEFAULT_REVISION: &str = "main";
const TIMEOUT_S: u64 = 10;
const MAX_REDIRECTS: u32 = 10;
const CHUNK: usize = 1 << 20;
const TRUE_VALUES: [&str; 4] = ["1", "ON", "YES", "TRUE"];

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn is_true(name: &str) -> bool {
    env(name).is_some_and(|v| TRUE_VALUES.contains(&v.to_uppercase().as_str()))
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(std::env::home_dir)
        .unwrap_or_else(|| "~".into())
}

/// `constants.HF_HUB_CACHE`: `$HF_HUB_CACHE`, `$HUGGINGFACE_HUB_CACHE`,
/// `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/...`.
pub fn cache_dir() -> PathBuf {
    if let Some(p) = env("HF_HUB_CACHE").or_else(|| env("HUGGINGFACE_HUB_CACHE")) {
        return p.into();
    }
    let hf_home = env("HF_HOME").map(PathBuf::from).unwrap_or_else(|| {
        let cache = env("XDG_CACHE_HOME").map_or_else(|| home().join(".cache"), PathBuf::from);
        cache.join("huggingface")
    });
    hf_home.join("hub")
}

/// `$HF_ENDPOINT` without trailing slashes.
pub fn endpoint() -> String {
    let e = env("HF_ENDPOINT").unwrap_or_else(|| DEFAULT_ENDPOINT.into());
    e.trim_end_matches('/').to_owned()
}

/// `HF_HUB_OFFLINE` (or `TRANSFORMERS_OFFLINE`) is set to a true value.
pub fn offline() -> bool {
    is_true("HF_HUB_OFFLINE") || is_true("TRANSFORMERS_OFFLINE")
}

/// `repo_folder_name`: `models--org--name`.
pub fn repo_folder(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

fn is_commit(rev: &str) -> bool {
    rev.len() == 40
        && rev
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// The cached snapshot folder for `revision`, if the ref and folder exist.
pub fn cached_snapshot(cache: &Path, repo: &str, revision: &str) -> Option<PathBuf> {
    let storage = cache.join(repo_folder(repo));
    let commit = if is_commit(revision) {
        revision.to_owned()
    } else {
        fs::read_to_string(storage.join("refs").join(revision)).ok()?
    };
    let snap = storage.join("snapshots").join(commit);
    snap.exists().then_some(snap)
}

/// `fnmatch.fnmatch` for `*` and `?` (the patterns the resolvers use).
pub fn fnmatch(name: &str, pattern: &str) -> bool {
    fn go(n: &[char], p: &[char]) -> bool {
        match p.split_first() {
            None => n.is_empty(),
            Some(('*', rest)) => (0..=n.len()).any(|i| go(&n[i..], rest)),
            Some(('?', rest)) => !n.is_empty() && go(&n[1..], rest),
            Some((c, rest)) => n.first() == Some(c) && go(&n[1..], rest),
        }
    }
    let n: Vec<char> = name.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    go(&n, &p)
}

fn agent(redirects: u32) -> Agent {
    let t = Some(Duration::from_secs(TIMEOUT_S));
    Agent::config_builder()
        .user_agent(http::USER_AGENT)
        .max_redirects(redirects)
        .timeout_connect(t)
        .timeout_per_read(t)
        .tls_config(http::tls_config())
        .http_status_as_error(false)
        .build()
        .into()
}

fn status_error(what: &str, status: u16) -> String {
    format!("{what}: HTTP {status}")
}

/// `HfApi.repo_info`: the commit of `revision` and the repo's file names.
fn repo_info(ep: &str, repo: &str, revision: &str) -> Result<(String, Vec<String>), String> {
    let url = format!("{ep}/api/models/{repo}/revision/{revision}");
    let mut resp = agent(MAX_REDIRECTS)
        .get(&url)
        .call()
        .map_err(|e| format!("{url}: {e}"))?;
    if resp.status() != 200 {
        return Err(status_error(&url, resp.status().as_u16()));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&body).map_err(|e| format!("{url}: {e}"))?;
    let sha = v["sha"].as_str().ok_or_else(|| format!("{url}: no sha"))?;
    let files = v["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s["rfilename"].as_str().map(str::to_owned))
        .collect();
    Ok((sha.to_owned(), files))
}

fn header(resp: &ureq::http::Response<ureq::Body>, name: &str) -> Option<String> {
    resp.headers().get(name)?.to_str().ok().map(str::to_owned)
}

/// HEAD the file without following redirects: (etag, download URL).
fn file_meta(ep: &str, repo: &str, commit: &str, file: &str) -> Result<(String, String), String> {
    let url = format!("{ep}/{repo}/resolve/{commit}/{file}");
    let resp = agent(0)
        .head(&url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|e| format!("{url}: {e}"))?;
    if resp.status().as_u16() >= 400 {
        return Err(status_error(&url, resp.status().as_u16()));
    }
    let etag = header(&resp, "x-linked-etag")
        .or_else(|| header(&resp, "etag"))
        .ok_or_else(|| format!("{url}: no ETag"))?;
    let etag = etag.trim_start_matches("W/").trim_matches('"').to_owned();
    let location = match header(&resp, "location") {
        Some(l) if l.starts_with('/') => format!("{ep}{l}"),
        Some(l) => l,
        None => url,
    };
    Ok((etag, location))
}

fn fetch_blob(url: &str, blob: &Path) -> Result<(), String> {
    let tmp = blob.with_extension("incomplete");
    let io = |e: io::Error| format!("{}: {e}", tmp.display());
    let mut resp = agent(MAX_REDIRECTS)
        .get(url)
        .call()
        .map_err(|e| format!("{url}: {e}"))?;
    if resp.status() != 200 {
        return Err(status_error(url, resp.status().as_u16()));
    }
    let mut body = resp.body_mut().with_config().limit(u64::MAX).reader();
    let mut out = fs::File::create(&tmp).map_err(io)?;
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = body.read(&mut buf).map_err(|e| format!("{url}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(io)?;
    }
    out.sync_all().map_err(io)?;
    fs::rename(&tmp, blob).map_err(io)
}

/// `snapshots/<commit>/<file>` -> `../../blobs/<etag>` (relative, one
/// `../` per directory level of `file`).
fn link(storage: &Path, commit: &str, file: &str, etag: &str) -> Result<(), String> {
    let pointer = storage.join("snapshots").join(commit).join(file);
    let depth = file.matches('/').count() + 2;
    let target = format!("{}blobs/{etag}", "../".repeat(depth));
    let parent = pointer.parent().unwrap_or(storage);
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let _ = fs::remove_file(&pointer);
    std::os::unix::fs::symlink(target, &pointer).map_err(|e| format!("{}: {e}", pointer.display()))
}

/// Download every file of `repo@revision` matching `patterns` into the
/// cache (skipping blobs already there); the snapshot folder.
pub fn download(
    cache: &Path,
    repo: &str,
    revision: &str,
    patterns: &[String],
) -> Result<PathBuf, String> {
    if offline() {
        return Err(format!(
            "{repo}: not in the cache and HF_HUB_OFFLINE is set"
        ));
    }
    let ep = endpoint();
    let (commit, files) = repo_info(&ep, repo, revision)?;
    let storage = cache.join(repo_folder(repo));
    let blobs = storage.join("blobs");
    fs::create_dir_all(&blobs).map_err(|e| format!("{}: {e}", blobs.display()))?;
    for file in files
        .iter()
        .filter(|f| patterns.iter().any(|p| fnmatch(f, p)))
    {
        let (etag, url) = file_meta(&ep, repo, &commit, file)?;
        let blob = blobs.join(&etag);
        if !blob.exists() {
            fetch_blob(&url, &blob)?;
        }
        link(&storage, &commit, file, &etag)?;
    }
    if revision != commit {
        let refs = storage.join("refs");
        fs::create_dir_all(&refs).map_err(|e| format!("{}: {e}", refs.display()))?;
        fs::write(refs.join(revision), &commit).map_err(|e| e.to_string())?;
    }
    let snap = storage.join("snapshots").join(&commit);
    fs::create_dir_all(&snap).map_err(|e| format!("{}: {e}", snap.display()))?;
    Ok(snap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnmatch_like_python() {
        assert!(fnmatch(
            "encoder-model.onnx_data",
            "encoder-model.onnx?data"
        ));
        assert!(fnmatch("a/b.txt", "*.txt"));
        assert!(!fnmatch("vocab.txt", "vocab.tx"));
        assert!(fnmatch("", "*"));
    }

    #[test]
    fn folder_and_commit() {
        assert_eq!(repo_folder("a/b-c"), "models--a--b-c");
        assert!(is_commit("109a6cdeeff6c99d6d0e487ae24cffdef58c3d84"));
        assert!(!is_commit("main"));
    }
}
