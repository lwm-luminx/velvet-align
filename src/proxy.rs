//! Words through AudienceKit, so the Mac needs no Musixmatch key of its own. velvet-align doesn't sign in anywhere;
//! Velvet Display does. So a song with no words here leaves a request in Velvet Display's `Lyrics Requests` folder,
//! Velvet Display fetches its words from AudienceKit (`Venue.music.lyrics`, which keeps them) and writes them into
//! `Lyrics Cache`, and the next look (the end of this run, or the next run) finds them there:
//!
//! - `<key>.json` in Lyrics Requests: the song (title, artist, Spotify track IDs, MBID, ISRC, duration).
//! - `<key>.lrc` (synced) or `<key>.txt` (plain words) in Lyrics Cache, or `<key>.none` when AudienceKit has none.
//!
//! The key is the recording's identity (`Recording::key`) hashed, the same on both sides.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use serde_json::{Map, Value, json};

use crate::lyrics::{Lyrics, from_lrc, non_empty_lines};
use crate::text;
use crate::timing::Recording;

/// A cached "none" is believed this long, then asked about again.
pub const NONE_FOR: Duration = Duration::from_secs(7 * 24 * 3600);

pub fn key(recording: &Recording) -> String {
    text::sha(&recording.key(), 24)
}

#[derive(Debug, PartialEq)]
pub enum Cached {
    Words(Lyrics),
    /// AudienceKit had none lately.
    None,
}

#[derive(Clone)]
pub struct Proxy {
    pub requests: PathBuf,
    pub cache: PathBuf,
    /// Waiting for answers; replaced in tests so they never wait.
    pub wait_hook: Option<fn(&Proxy, Duration)>,
}

impl Proxy {
    pub fn new(requests: PathBuf, cache: PathBuf) -> Proxy {
        Proxy { requests, cache, wait_hook: None }
    }

    /// The cached words; `Cached::None` when AudienceKit had none lately; None when nothing is cached.
    pub fn cached(&self, recording: &Recording) -> Option<Cached> {
        let name = key(recording);
        let path = |suffix: &str| self.cache.join(format!("{name}.{suffix}"));
        if let Ok(text) = std::fs::read_to_string(path("lrc")) {
            let timed = from_lrc(&text, false, "audiencekit");
            if timed.times.iter().any(Option::is_some) {
                return Some(Cached::Words(timed));
            }
        }
        if let Ok(text) = std::fs::read_to_string(path("txt")) {
            let lines = non_empty_lines(&text);
            if !lines.is_empty() {
                return Some(Cached::Words(Lyrics::plain(lines, false, "audiencekit")));
            }
        }
        let fresh = std::fs::metadata(path("none"))
            .and_then(|m| m.modified())
            .ok()
            .and_then(|m| SystemTime::now().duration_since(m).ok())
            .is_some_and(|age| age < NONE_FOR);
        fresh.then_some(Cached::None)
    }

    /// Leaves a request for Velvet Display; false when the folder can't be written.
    pub fn request(&self, recording: &Recording) -> bool {
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(&self.requests)?;
            let mut body = Map::new();
            let fields: [(&str, Value); 6] = [
                ("title", json!(recording.title)),
                ("artist", json!(recording.artist)),
                ("isrc", json!(recording.isrc)),
                ("musicbrainzRecordingId", json!(recording.musicbrainz_recording_id)),
                ("spotifyTrackIds", json!(recording.spotify_track_ids)),
                ("duration", json!(recording.duration)),
            ];
            for (k, v) in fields {
                // What Python counts as true: no nulls, empty strings or lists, or a zero duration.
                let truthy = match &v {
                    Value::Null => false,
                    Value::String(s) => !s.is_empty(),
                    Value::Array(a) => !a.is_empty(),
                    Value::Number(n) => n.as_f64() != Some(0.0),
                    _ => true,
                };
                if truthy {
                    body.insert(k.into(), v);
                }
            }
            let target = self.requests.join(format!("{}.json", key(recording)));
            let partial = target.with_extension("partial");
            std::fs::write(&partial, serde_json::to_string(&Value::Object(body)).unwrap())?;
            std::fs::rename(partial, target)
        };
        write().is_ok()
    }

    pub fn pending(&self) -> usize {
        count_json(&self.requests)
    }

    /// Waits for Velvet Display to answer the requests: until none are left, `timeout` passes, or nothing has been
    /// answered for `stall` (Velvet Display isn't running, or isn't signed in).
    pub fn wait(&self, timeout: Duration) {
        if let Some(hook) = self.wait_hook {
            return hook(self, timeout);
        }
        let (stall, poll) = (Duration::from_secs(120), Duration::from_secs(10));
        let start = Instant::now();
        let mut last_change = start;
        let mut left = self.pending();
        while left > 0 && start.elapsed() < timeout && last_change.elapsed() < stall {
            std::thread::sleep(poll);
            let now = self.pending();
            if now != left {
                left = now;
                last_change = Instant::now();
            }
        }
    }
}

fn count_json(folder: &Path) -> usize {
    std::fs::read_dir(folder)
        .map(|d| d.filter_map(Result::ok).filter(|e| e.path().extension().is_some_and(|x| x == "json")).count())
        .unwrap_or(0)
}
