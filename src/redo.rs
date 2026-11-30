//! Songs a venue marked as badly timed (Velvet Display's Bad Timing): requests in the Timing folder's Redo folder, one
//! JSON file a song, `{"recording": {title, artist, spotifyTrackIds, musicbrainzRecordingId, isrc}, "model": the model
//! whose timing was bad, "lines": whether the line times were off too, "at": when}`.
//!
//! Velvet Display moves the bad timing file into `Timing/Rejected`, so the next run times the song again. To keep it
//! from making the same timing, that run uses the other separation setting than the bad one's (the whole mix when
//! the vocal stem misled it, the vocal stem when the mix did). The request goes once the new timing is written.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::lyrics::normalized_name;
use crate::timing::{Recording, isrc_code};

#[derive(Clone, Debug)]
pub struct Request {
    pub path: PathBuf,
    pub title: String,
    pub artist: Option<String>,
    pub spotify_track_ids: Vec<String>,
    pub mbid: Option<String>,
    pub isrc: Option<String>,
    pub model: Option<String>,
    pub lines: bool,
}

impl Request {
    pub fn matches(&self, recording: &Recording) -> bool {
        if let (Some(a), Some(b)) = (&self.mbid, &recording.musicbrainz_recording_id)
            && !a.is_empty()
            && !b.is_empty()
            && a.to_lowercase() == b.to_lowercase()
        {
            return true;
        }
        if let (Some(a), Some(b)) = (&self.isrc, &recording.isrc)
            && !a.is_empty()
            && !b.is_empty()
            && isrc_code(a) == isrc_code(b)
        {
            return true;
        }
        let mine: HashSet<_> = self.spotify_track_ids.iter().collect();
        if recording.spotify_track_ids.iter().any(|i| mine.contains(i)) {
            return true;
        }
        !self.title.is_empty()
            && normalized_name(&format!("{} - {}", self.artist.as_deref().unwrap_or(""), self.title))
                == normalized_name(&format!("{} - {}", recording.artist.as_deref().unwrap_or(""), recording.title))
    }

    /// The separation setting to time it with: the other one than the bad timing's model used.
    pub fn separate(&self, default: bool, separator: &str) -> bool {
        match self.model.as_deref().filter(|m| !m.is_empty()) {
            None => !default,
            Some(model) => !model.split_whitespace().any(|w| w == separator),
        }
    }

    pub fn done(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The Redo folder's requests, oldest (by name) first; unreadable ones are left alone.
pub fn requests(out: &Path) -> Vec<Request> {
    let Ok(entries) = std::fs::read_dir(out.join("Redo")) else { return vec![] };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    paths
        .into_iter()
        .filter_map(|path| {
            let data: Value = serde_json::from_str(&std::fs::read_to_string(&path).ok()?).ok()?;
            let r = data.get("recording").cloned().unwrap_or(Value::Null);
            let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).map(String::from);
            Some(Request {
                title: s(&r, "title").unwrap_or_default(),
                artist: s(&r, "artist"),
                spotify_track_ids: r
                    .get("spotifyTrackIds")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().map(|i| i.as_str().map_or_else(|| i.to_string(), String::from)).collect())
                    .unwrap_or_default(),
                mbid: s(&r, "musicbrainzRecordingId"),
                isrc: s(&r, "isrc"),
                model: s(&data, "model"),
                lines: data.get("lines").is_some_and(|v| v.as_bool().unwrap_or(!v.is_null())),
                path,
            })
        })
        .collect()
}

pub fn find(out: &Path, recording: &Recording) -> Option<Request> {
    requests(out).into_iter().find(|r| r.matches(recording))
}
