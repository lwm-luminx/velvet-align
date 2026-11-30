//! The public domain songs in tests/public_domain/songs.json: where each text and recording comes from, and the
//! download into tests/public_domain/.cache/ (git-ignored), checked against its pinned sha256. Nothing downloaded is
//! committed. Shared by the tests and `examples/fetch_public_domain.rs`.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const USER_AGENT: &str = "velvet-align-tests/1.0 (https://github.com/lwm-luminx/velvet-align)";

pub fn here() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/public_domain")
}

pub fn manifest_path() -> PathBuf {
    here().join("songs.json")
}

pub fn cache() -> PathBuf {
    here().join(".cache")
}

pub fn manifest() -> Value {
    serde_json::from_str(&std::fs::read_to_string(manifest_path()).unwrap()).unwrap()
}

pub fn songs() -> Vec<Value> {
    manifest()["songs"].as_array().unwrap().clone()
}

pub fn lyrics_path(song: &Value) -> PathBuf {
    cache().join(format!("{}.txt", song["id"].as_str().unwrap()))
}

pub fn audio_path(song: &Value) -> PathBuf {
    let download = song["recording"]["download"].as_str().unwrap_or_default();
    let suffix = Path::new(download).extension().map_or("audio".into(), |e| e.to_string_lossy().into_owned());
    cache().join(format!("{}.{suffix}", song["id"].as_str().unwrap()))
}

static POEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?si)<poem[^>]*>(.*?)</poem>").unwrap());
static REF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?si)<ref[^>]*>.*?</ref>|<ref[^>]*/>").unwrap());
static TEMPLATE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{\{[^{}]*\}\}").unwrap());
static LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]").unwrap());
static MARKUP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"'''?|<[^>]+>").unwrap());
static SPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
// Lines that label a part of the song rather than being sung.
static LABEL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(chorus|refrain|verse|stanza)\b[\s.:\dIVX]*$").unwrap());

/// The sung lines of a Wikisource page: its <poem> blocks without wiki markup, part labels or blank lines.
pub fn sung_lines(wikitext: &str) -> Vec<String> {
    let mut lines = vec![];
    for block in POEM.captures_iter(wikitext) {
        let block = REF.replace_all(&block[1], "").into_owned();
        let block = TEMPLATE.replace_all(&block, "").into_owned();
        let block = LINK.replace_all(&block, "$1").into_owned();
        let block = MARKUP.replace_all(&block, "").into_owned();
        for raw in block.lines() {
            let line = SPACE.replace_all(&raw.replace("&nbsp;", " "), " ").trim_matches([' ', ':']).to_string();
            if !line.is_empty() && !LABEL.is_match(&line) {
                lines.push(line);
            }
        }
    }
    lines
}

fn download(url: &str) -> Result<Vec<u8>, String> {
    let mut reply = ureq::get(url).header("User-Agent", USER_AGENT).call().map_err(|e| format!("{url}: {e}"))?;
    reply.body_mut().with_config().limit(200 << 20).read_to_vec().map_err(|e| e.to_string())
}

fn check(name: &str, data: &[u8], entry: &mut Value, pin: bool) -> Result<(), String> {
    let digest = hex::encode(Sha256::digest(data));
    match entry["sha256"].as_str() {
        _ if pin => entry["sha256"] = Value::String(digest),
        Some(pinned) if pinned != digest => {
            return Err(format!(
                "{name}: the source changed (sha256 {digest}, pinned {pinned}). Check it is still the \
                                public domain text or recording, then fetch with --pin."
            ));
        }
        Some(_) => {}
        None => eprintln!("{name}: not pinned yet (sha256 {digest}); fetch with --pin"),
    }
    Ok(())
}

/// Fetches what's missing (everything, with `pin`, writing the sha256s into songs.json); only these ids if given.
pub fn fetch(pin: bool, only: &[String]) -> Result<(), String> {
    let mut data = manifest();
    std::fs::create_dir_all(cache()).map_err(|e| e.to_string())?;
    for song in data["songs"].as_array_mut().unwrap() {
        let id = song["id"].as_str().unwrap().to_string();
        if !only.is_empty() && !only.contains(&id) {
            continue;
        }
        if pin || !lyrics_path(song).exists() {
            let raw = download(song["lyrics"]["raw"].as_str().unwrap())?;
            check(&format!("{id} lyrics"), &raw, &mut song["lyrics"], pin)?;
            let lines = sung_lines(&String::from_utf8_lossy(&raw));
            if lines.is_empty() {
                return Err(format!("{id}: no <poem> lines at {}", song["lyrics"]["source"]));
            }
            std::fs::write(lyrics_path(song), lines.join("\n") + "\n").map_err(|e| e.to_string())?;
        }
        if song["recording"].is_object() && (pin || !audio_path(song).exists()) {
            let audio = download(song["recording"]["download"].as_str().unwrap())?;
            check(&format!("{id} recording"), &audio, &mut song["recording"], pin)?;
            std::fs::write(audio_path(song), audio).map_err(|e| e.to_string())?;
        }
    }
    if pin {
        std::fs::write(manifest_path(), velvet_align::timing::to_json_text(&data) + "\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The song's sung lines, fetching them first with VELVET_ALIGN_FETCH=1; None when they aren't fetched.
pub fn lines(song: &Value) -> Option<Vec<String>> {
    let path = lyrics_path(song);
    if !path.exists() && std::env::var("VELVET_ALIGN_FETCH").as_deref() == Ok("1") {
        fetch(false, &[song["id"].as_str().unwrap().to_string()]).unwrap();
    }
    let text = std::fs::read_to_string(path).ok()?;
    Some(text.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect())
}
