//! A night's whole set at once (`velvet-align --folder`): the audio files in a folder, or a playlist's tracks matched
//! to them, so the Mac can time every song before the night instead of one at a time while it plays.
//!
//! A playlist is a track list file, because the tool doesn't sign in anywhere: a CSV with Exportify's columns
//! ("Track URI", "Track Name", "Artist Name(s)", "ISRC"), a JSON list of tracks (`spotifyTrackId`, `title`, `artist`,
//! `isrc`; AudienceKit's media playlist entries have these), or plain text with one Spotify track link or ID a line.
//! Each track takes the folder's file with its Spotify ID in the name, else its ISRC tag, else its artist and title,
//! else its title alone. Tracks with no file are listed (`--missing` writes them to a CSV, a shopping list).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::lyrics::normalized_name;
use crate::run::{CACHED, FAILED, NO_AUDIO, NO_LYRICS, REQUESTED, Song, TIMED};
use crate::timing::{Recording, isrc_code};

pub const AUDIO_SUFFIXES: [&str; 10] = ["m4a", "mp3", "flac", "wav", "aif", "aiff", "alac", "ogg", "opus", "caf"];
static TRACK_NUMBER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:\d{1,2}[-.])?\d{1,3}\s*(?:[-._)]\s*|\s+)").unwrap());
static LOOSE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*[(\[].*?[)\]]|\s+-\s+.*$").unwrap());
static TRACK_IN_LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"track[:/]").unwrap());
static ARTIST_SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s*[,;]\s*").unwrap());

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub spotify_track_id: Option<String>,
    pub isrc: Option<String>,
}

/// Each run of exactly 22 ASCII letters and digits (a Spotify track ID standing alone): its byte range.
fn spotify_ids(value: &str) -> Vec<(usize, usize)> {
    let bytes = value.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            if i - start == 22 {
                out.push((start, i));
            }
        } else {
            i += 1;
        }
    }
    out
}

/// The first Spotify track ID standing alone in a file name.
pub fn spotify_id_in(name: &str) -> Option<String> {
    spotify_ids(name).first().map(|(a, b)| name[*a..*b].to_string())
}

/// The track ID in a Spotify link, URI or bare ID.
pub fn spotify_id(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    let value = if value.contains("track") { TRACK_IN_LINK.split(value).last().unwrap_or(value) } else { value };
    spotify_id_in(value.split('?').next().unwrap_or(""))
}

/// The folder's audio files, its subfolders' too, in name order; hidden files left out.
pub fn audio_files(folder: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if path.is_dir() {
                walk(&path, out);
            } else if path.is_file()
                && path
                    .extension()
                    .is_some_and(|e| AUDIO_SUFFIXES.contains(&e.to_string_lossy().to_lowercase().as_str()))
            {
                out.push(path);
            }
        }
    }
    let mut out = vec![];
    walk(folder, &mut out);
    out.sort();
    out
}

fn first_artist(value: &str) -> Option<String> {
    ARTIST_SPLIT.split(value.trim()).next().filter(|a| !a.is_empty()).map(String::from)
}

/// The first artist of a string ("A, B" or "A;B") or a list of names or {"name": ...}.
fn json_artist(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::Array(a) => match a.first()? {
            Value::Object(o) => o.get("name").and_then(Value::as_str).and_then(first_artist),
            Value::String(s) => first_artist(s),
            _ => None,
        },
        Value::String(s) => first_artist(s),
        other => first_artist(&other.to_string()),
    }
}

pub fn read_playlist(path: &Path) -> Result<Vec<Track>, String> {
    let content = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let content = content.trim_start_matches('\u{feff}');
    let suffix = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    match suffix.as_str() {
        "json" => Ok(json_tracks(&serde_json::from_str(content).map_err(|e| e.to_string())?)),
        "csv" => csv_tracks(content),
        _ => Ok(content
            .lines()
            .filter_map(|l| spotify_id(Some(l)))
            .map(|id| Track { spotify_track_id: Some(id), ..Default::default() })
            .collect()),
    }
}

fn csv_tracks(content: &str) -> Result<Vec<Track>, String> {
    let mut reader = csv::ReaderBuilder::new().flexible(true).from_reader(content.as_bytes());
    let headers: Vec<String> =
        reader.headers().map_err(|e| e.to_string())?.iter().map(|h| h.trim().to_lowercase()).collect();
    let mut tracks = vec![];
    for row in reader.records() {
        let row = row.map_err(|e| e.to_string())?;
        let pick = |names: &[&str]| -> Option<String> {
            names.iter().find_map(|name| {
                let i = headers.iter().position(|h| h == name)?;
                row.get(i).map(str::trim).filter(|v| !v.is_empty()).map(String::from)
            })
        };
        tracks.push(Track {
            title: pick(&["track name", "title", "name", "song"]),
            artist: pick(&["artist name(s)", "artist", "artists", "artist name"]).and_then(|a| first_artist(&a)),
            spotify_track_id: spotify_id(
                pick(&["track uri", "spotify id", "spotify_track_id", "spotifytrackid", "uri", "id", "url"]).as_deref(),
            ),
            isrc: pick(&["isrc"]),
        });
    }
    Ok(tracks)
}

fn json_tracks(data: &Value) -> Vec<Track> {
    let list = match data {
        Value::Object(o) => ["tracks", "entries", "items"].iter().find_map(|k| o.get(*k).and_then(Value::as_array)),
        Value::Array(a) => Some(a),
        _ => None,
    };
    let s = |e: &Value, k: &str| e.get(k).and_then(Value::as_str).filter(|v| !v.is_empty()).map(String::from);
    list.into_iter()
        .flatten()
        .filter(|e| e.is_object())
        .map(|entry| {
            // A playlist entry may hold its track (Spotify's "track", AudienceKit's "mediaItem").
            let entry =
                entry.get("track").or_else(|| entry.get("mediaItem")).filter(|t| t.is_object()).unwrap_or(entry);
            Track {
                title: s(entry, "title").or_else(|| s(entry, "name")),
                artist: json_artist(entry.get("artist").filter(|v| !v.is_null()).or_else(|| entry.get("artists"))),
                spotify_track_id: spotify_id(
                    s(entry, "spotifyTrackId")
                        .or_else(|| s(entry, "spotify_track_id"))
                        .or_else(|| s(entry, "uri"))
                        .or_else(|| s(entry, "id"))
                        .as_deref(),
                ),
                isrc: s(entry, "isrc").or_else(|| entry.get("external_ids").and_then(|x| s(x, "isrc"))),
            }
        })
        .collect()
}

/// (artist, title) from "Artist - Title", without a leading track number or a Spotify ID.
pub fn name_from_stem(stem: &str) -> (Option<String>, String) {
    let mut cleaned = String::new();
    let mut at = 0;
    for (a, b) in spotify_ids(stem) {
        cleaned.push_str(&stem[at..a]);
        at = b;
    }
    cleaned.push_str(&stem[at..]);
    let stem = cleaned.trim_matches(|c| c == ' ' || c == '-' || c == '_');
    let stem = TRACK_NUMBER.replace(stem, "");
    let stem = stem.trim();
    match stem.split_once(" - ") {
        Some((artist, title)) => (Some(artist.trim().to_string()).filter(|a| !a.is_empty()), title.trim().to_string()),
        None => (None, stem.to_string()),
    }
}

/// A song from its file: tags first, then the file name ("Artist - Title", a Spotify ID anywhere in it).
pub fn song_from_file(path: &Path) -> Song {
    let mut recording = Recording::default();
    crate::identity::read_tags(path, &mut recording);
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let (artist, title) = name_from_stem(&stem);
    Song {
        audio: path.to_path_buf(),
        title: Some(if recording.title.is_empty() { title } else { recording.title }),
        artist: recording.artist.or(artist),
        isrc: recording.isrc,
        spotify_track_ids: spotify_id_in(&stem).into_iter().collect(),
        ..Default::default()
    }
}

/// A title without its "(Remastered 2011)", "[feat. X]" or " - Live" parts, for a looser match.
pub fn loose(title: &str) -> String {
    LOOSE.replace_all(title, "").trim().to_string()
}

/// Each track with the folder's file for it, in the playlist's order; and the tracks with no file. A file is used
/// once: a playlist that repeats a song times it once.
pub fn match_tracks(tracks: &[Track], files: &[PathBuf]) -> (Vec<Song>, Vec<Track>) {
    let songs_by_file: HashMap<&PathBuf, Song> = files.iter().map(|f| (f, song_from_file(f))).collect();
    let mut keyed: HashMap<String, Vec<&PathBuf>> = HashMap::new();
    for file in files {
        let song = &songs_by_file[file];
        let mut keys: Vec<String> = song.spotify_track_ids.iter().map(|i| format!("spotify:{i}")).collect();
        if let Some(isrc) = song.isrc.as_deref().filter(|i| !i.is_empty()) {
            keys.push(format!("isrc:{}", isrc_code(isrc)));
        }
        if let Some(title) = song.title.as_deref().filter(|t| !t.is_empty()) {
            let mut titles = vec![title.to_string(), loose(title)];
            titles.dedup();
            for t in titles {
                if let Some(artist) = song.artist.as_deref().filter(|a| !a.is_empty()) {
                    keys.push(format!("name:{}", normalized_name(&format!("{artist} - {t}"))));
                }
                keys.push(format!("title:{}", normalized_name(&t)));
            }
        }
        for key in keys {
            keyed.entry(key).or_default().push(file);
        }
    }
    let mut used: HashSet<&PathBuf> = HashSet::new();
    let (mut songs, mut missing) = (vec![], vec![]);
    for track in tracks {
        let mut keys = vec![];
        if let Some(id) = &track.spotify_track_id {
            keys.push(format!("spotify:{id}"));
        }
        if let Some(isrc) = track.isrc.as_deref().filter(|i| !i.is_empty()) {
            keys.push(format!("isrc:{}", isrc_code(isrc)));
        }
        if let Some(title) = track.title.as_deref().filter(|t| !t.is_empty()) {
            let titles = [title.to_string(), loose(title)];
            if let Some(artist) = track.artist.as_deref().filter(|a| !a.is_empty()) {
                for t in &titles {
                    keys.push(format!("name:{}", normalized_name(&format!("{artist} - {t}"))));
                }
            }
            for t in &titles {
                keys.push(format!("title:{}", normalized_name(t)));
            }
        }
        let candidates = || keys.iter().flat_map(|k| keyed.get(k).into_iter().flatten().copied());
        let Some(file) = candidates().find(|f| !used.contains(f)) else {
            // Played twice in the playlist: already matched.
            if !candidates().any(|f| used.contains(f)) {
                missing.push(track.clone());
            }
            continue;
        };
        used.insert(file);
        let song = &songs_by_file[file];
        let mut ids = song.spotify_track_ids.clone();
        if let Some(id) = &track.spotify_track_id
            && !ids.contains(id)
        {
            ids.push(id.clone());
        }
        // The playlist's names are what Spotify (and so the screen) calls the song.
        songs.push(Song {
            audio: file.clone(),
            title: track.title.clone().or_else(|| song.title.clone()),
            artist: track.artist.clone().or_else(|| song.artist.clone()),
            isrc: track.isrc.clone().or_else(|| song.isrc.clone()),
            spotify_track_ids: ids,
            ..Default::default()
        });
    }
    (songs, missing)
}

pub fn write_missing(path: &Path, missing: &[Track]) -> Result<(), String> {
    let mut writer = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
    writer.write_record(["Spotify ID", "Title", "Artist", "ISRC"]).map_err(|e| e.to_string())?;
    for t in missing {
        let f = |v: &Option<String>| v.clone().unwrap_or_default();
        writer
            .write_record([f(&t.spotify_track_id), f(&t.title), f(&t.artist), f(&t.isrc)])
            .map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())
}

pub fn song_label(song: &Song) -> String {
    let title = song
        .title
        .clone()
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| song.audio.file_stem().unwrap_or_default().to_string_lossy().into_owned());
    match song.artist.as_deref().filter(|a| !a.is_empty()) {
        Some(a) => format!("{a} - {title}"),
        None => title,
    }
}

pub fn track_label(track: &Track) -> String {
    let title =
        track.title.clone().filter(|t| !t.is_empty()).or_else(|| track.spotify_track_id.clone()).unwrap_or_default();
    match track.artist.as_deref().filter(|a| !a.is_empty()) {
        Some(a) => format!("{a} - {title}"),
        None => title,
    }
}

pub fn summary(results: &HashMap<String, Vec<String>>, dry_run: bool) -> String {
    let order = ["to time", "to extract", "features ready", TIMED, CACHED, REQUESTED, NO_LYRICS, NO_AUDIO, FAILED];
    let counts: Vec<String> = order
        .iter()
        .filter_map(|o| results.get(*o).filter(|r| !r.is_empty()).map(|r| format!("{o} {}", r.len())))
        .collect();
    let counts = if counts.is_empty() { "nothing to time".to_string() } else { counts.join(", ") };
    let mut lines = vec![format!("{}{counts}", if dry_run { "Would time: " } else { "Done: " })];
    for outcome in ["to time", REQUESTED, NO_LYRICS, NO_AUDIO, FAILED] {
        for name in results.get(outcome).into_iter().flatten() {
            lines.push(format!("  {outcome}: {name}"));
        }
    }
    lines.join("\n")
}
