//! What a sweep of a music library already knows about each file (`.velvet-align/library.json` in the Timing folder),
//! so running `velvet-align --folder` again over thousands of songs only works on what's new: a file that was timed
//! (and whose timing file is still there) is skipped without fetching its words again, MusicBrainz is asked about each
//! file once, and a file with no lyrics is tried again only after a week. A file is known by its path, size and
//! modification time: replacing it starts over. The file is the same as the Python tool's.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

use crate::timing::{Recording, WorkLink};

pub const RETRY_NO_LYRICS: f64 = 7.0 * 24.0 * 3600.0;

pub fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub struct Library {
    pub path: PathBuf,
    pub entries: Map<String, Value>,
}

fn stamp(audio: &Path) -> Option<Value> {
    let m = std::fs::metadata(audio).ok()?;
    let mtime = m.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs();
    Some(json!([m.len(), mtime]))
}

fn key(audio: &Path) -> String {
    std::fs::canonicalize(audio).unwrap_or_else(|_| audio.to_path_buf()).to_string_lossy().into_owned()
}

impl Library {
    pub fn open(timing_folder: &Path) -> Library {
        let path = timing_folder.join(".velvet-align").join("library.json");
        let entries = std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        Library { path, entries }
    }

    /// What's known of this file, if it hasn't changed since.
    pub fn entry(&self, audio: &Path) -> Option<&Map<String, Value>> {
        let entry = self.entries.get(&key(audio))?.as_object()?;
        (entry.get("stamp") == stamp(audio).as_ref()).then_some(entry)
    }

    pub fn update(&mut self, audio: &Path, values: &[(&str, Value)]) {
        let mut entry = self.entry(audio).cloned().unwrap_or_else(|| {
            let mut m = Map::new();
            m.insert("stamp".into(), stamp(audio).unwrap_or(Value::Null));
            m
        });
        for (k, v) in values {
            entry.insert((*k).into(), v.clone());
        }
        self.entries.insert(key(audio), Value::Object(entry));
    }

    /// Why this file needs no work this time: already timed (its timing file still in `out`, and MusicBrainz already
    /// asked when `identify`), or no lyrics a little while ago; None when it does.
    pub fn skip(&self, audio: &Path, out: &Path, identify: bool) -> Option<&'static str> {
        let entry = self.entry(audio)?;
        if let Some(timed) = entry.get("timed").and_then(Value::as_str).filter(|t| !t.is_empty())
            && out.join(timed).exists()
            && (!identify || entry.contains_key("musicbrainz"))
        {
            return Some(crate::run::CACHED);
        }
        if let Some(when) = entry.get("no_lyrics").and_then(Value::as_f64).filter(|w| *w != 0.0)
            && unix_now() - when < RETRY_NO_LYRICS
        {
            return Some(crate::run::NO_LYRICS);
        }
        None
    }

    /// MusicBrainz's answer for the file, when it was asked: {"method", "recording": {...}, "works": [...]}.
    pub fn identity(&self, audio: &Path) -> Option<Value> {
        self.entry(audio)?.get("musicbrainz").cloned()
    }

    /// Enabling melody or upgrading the model must not reuse a timing made without it.
    pub fn skip_with_model(&self, audio: &Path, out: &Path, identify: bool, model: &str) -> Option<&'static str> {
        self.skip_if_current(audio, out, identify, model, |_| true)
    }

    pub(crate) fn skip_if_current(
        &self,
        audio: &Path,
        out: &Path,
        identify: bool,
        model: &str,
        current: impl FnOnce(&Value) -> bool,
    ) -> Option<&'static str> {
        let outcome = self.skip(audio, out, identify)?;
        if outcome == crate::run::CACHED {
            let file = self.entry(audio)?.get("timed")?.as_str()?;
            let doc: Value = serde_json::from_slice(&std::fs::read(out.join(file)).ok()?).ok()?;
            if !current(&doc) {
                return None;
            }
            // A per-song redo intentionally flips separation. Remember the caller's requested model
            // as well so the next ordinary sweep doesn't undo that correction.
            if doc.get("model").and_then(Value::as_str) != Some(model)
                && self.entry(audio)?.get("requested_model").and_then(Value::as_str) != Some(model)
            {
                return None;
            }
        }
        Some(outcome)
    }

    pub fn remember_identity(&mut self, audio: &Path, method: Option<&str>, recording: &Recording, works: &[WorkLink]) {
        let mut r = Map::new();
        if !recording.title.is_empty() {
            r.insert("title".into(), json!(recording.title));
        }
        for (k, v) in [
            ("artist", &recording.artist),
            ("isrc", &recording.isrc),
            ("musicbrainz_recording_id", &recording.musicbrainz_recording_id),
        ] {
            if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
                r.insert(k.into(), json!(v));
            }
        }
        if !recording.spotify_track_ids.is_empty() {
            r.insert("spotify_track_ids".into(), json!(recording.spotify_track_ids));
        }
        self.update(audio, &[("musicbrainz", json!({"method": method, "recording": r, "works": works}))]);
    }

    pub fn save(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.path.parent().unwrap())?;
        crate::atomic::write(&self.path, crate::timing::to_json_text(&Value::Object(self.entries.clone())))
    }
}

/// A remembered MusicBrainz answer put back on the recording (what the file's tags didn't already say).
pub fn apply_identity(known: &Value, recording: &mut Recording) -> (Option<String>, Vec<WorkLink>) {
    if let Some(r) = known.get("recording").and_then(Value::as_object) {
        let s = |k: &str| r.get(k).and_then(Value::as_str).map(String::from);
        if recording.title.is_empty() {
            recording.title = s("title").unwrap_or_default();
        }
        let fill = |field: &mut Option<String>, k: &str| {
            if field.as_deref().is_none_or(str::is_empty) {
                if let Some(v) = s(k) {
                    *field = Some(v);
                }
            }
        };
        fill(&mut recording.artist, "artist");
        fill(&mut recording.isrc, "isrc");
        fill(&mut recording.musicbrainz_recording_id, "musicbrainz_recording_id");
        if recording.spotify_track_ids.is_empty()
            && let Some(ids) = r.get("spotify_track_ids").and_then(Value::as_array)
        {
            recording.spotify_track_ids = ids.iter().filter_map(|i| i.as_str().map(String::from)).collect();
        }
    }
    let works = known
        .get("works")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|w| serde_json::from_value(w.clone()).ok()).collect())
        .unwrap_or_default();
    (known.get("method").and_then(Value::as_str).map(String::from), works)
}
