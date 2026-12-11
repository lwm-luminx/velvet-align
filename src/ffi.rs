//! The C library, for Velvet Display (Swift, sandboxed) and Arbiter: no Python, no subprocess. Requests and answers
//! are JSON strings; every string this library returns is freed with `velvet_align_free_string`. The models are
//! loaded on the first song and kept for the next (one set of models per process, guarded by a lock). The header is
//! `include/velvet_align.h`.
//!
//! The settings any request takes (all optional): `out` (the Timing folder), `models` (the models folder),
//! `device` ("auto", "cpu" or "coreml"; auto runs on the CPU), `separate` (default true), `force`, `lyricsFolder`, `musixmatchKey`,
//! `noAudiencekit`, `noMusicbrainz`, `musicbrainzServer`, `cmudict` (a CMUdict file).

use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{Map, Value, json};

use crate::lyrics::Lyrics;
use crate::run::{self, Aligner, Options, Prepared, Session, Song};

/// The progress hook of `velvet_align_time_folder`: the context, the song's number and the total, its name, and its
/// outcome when it's done (NULL as it starts). The strings live only for the call.
pub type ProgressCallback = Option<
    unsafe extern "C" fn(
        context: *mut c_void,
        number: usize,
        total: usize,
        song: *const c_char,
        outcome: *const c_char,
    ),
>;

type Models = (PathBuf, String, Box<dyn Aligner + Send>);
static MODELS: Mutex<Option<Models>> = Mutex::new(None);

fn string(request: &Map<String, Value>, key: &str) -> Option<String> {
    request.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from)
}

fn flag(request: &Map<String, Value>, key: &str) -> Option<bool> {
    request.get(key).and_then(Value::as_bool)
}

fn strings(request: &Map<String, Value>, key: &str) -> Vec<String> {
    request
        .get(key)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

/// The run's settings from a request.
pub fn options(request: &Map<String, Value>) -> Options {
    if let Some(path) = string(request, "cmudict") {
        crate::text::load_cmudict(Some(Path::new(&path)));
    }
    Options {
        lyrics_folder: string(request, "lyricsFolder").map(PathBuf::from),
        musixmatch_key: string(request, "musixmatchKey").or_else(|| std::env::var("MUSIXMATCH_API_KEY").ok()),
        no_audiencekit: flag(request, "noAudiencekit").unwrap_or(false),
        musicbrainz_dsn: string(request, "musicbrainzDsn"),
        musicbrainz_server: string(request, "musicbrainzServer"),
        no_musicbrainz: flag(request, "noMusicbrainz").unwrap_or(false),
        out: string(request, "out").map(PathBuf::from),
        device: string(request, "device").unwrap_or_else(|| "auto".into()),
        no_separate: !flag(request, "separate").unwrap_or(true),
        force: flag(request, "force").unwrap_or(false),
        models: string(request, "models").map(PathBuf::from),
        dry_run: flag(request, "dryRun").unwrap_or(false),
        melody: flag(request, "melody").unwrap_or(false) || flag(request, "all").unwrap_or(false),
        features: flag(request, "features").unwrap_or(false)
            || flag(request, "all").unwrap_or(false)
            || flag(request, "featuresOnly").unwrap_or(false),
        features_only: flag(request, "featuresOnly").unwrap_or(false),
        no_embeddings: flag(request, "noEmbeddings").unwrap_or(false),
        sound_models: strings(request, "soundModels"),
    }
}

/// The song a request names: its audio, what's known of it, and its words (a file, or the lines themselves).
pub fn song(request: &Map<String, Value>) -> Result<Song, String> {
    let audio = string(request, "audio").ok_or("no audio")?;
    let lines = strings(request, "lines");
    let words = if lines.is_empty() {
        None
    } else {
        let mut times: Vec<Option<f64>> = request
            .get("times")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(Value::as_f64).collect())
            .unwrap_or_default();
        times.resize(lines.len(), None);
        Some(Lyrics {
            lines,
            times,
            venue_owned: flag(request, "venueOwned").unwrap_or(true),
            source: string(request, "source").unwrap_or_else(|| "venue".into()),
        })
    };
    Ok(Song {
        audio: PathBuf::from(audio),
        title: string(request, "title"),
        artist: string(request, "artist"),
        album: string(request, "album"),
        isrc: string(request, "isrc"),
        mbid: string(request, "mbid"),
        spotify_track_ids: strings(request, "spotifyTrackIds"),
        works: strings(request, "works"),
        lyrics: string(request, "lyricsFile").map(PathBuf::from),
        words,
    })
}

/// The models for these settings, loaded once and kept.
fn with_models<T>(options: &Options, f: impl FnOnce(&mut dyn Aligner) -> T) -> T {
    let mut guard = match MODELS.lock() {
        Ok(g) => g,
        Err(poisoned) => {
            // A prior panic may have left an aligner session in a half-mutated state; drop and re-init.
            let mut g = poisoned.into_inner();
            *g = None;
            g
        }
    };
    let folder = options.models.clone().unwrap_or_default();
    if !guard.as_ref().is_some_and(|(f, d, _)| *f == folder && *d == options.device) {
        *guard =
            Some((folder, options.device.clone(), crate::default_aligner(options.models.as_deref(), &options.device)));
    }
    f(&mut *guard.as_mut().unwrap().2)
}

/// One song: the answer `{"outcome", "file"?, "message"?, "document"?, "error"?}`.
pub fn time_song(request: &Map<String, Value>) -> Value {
    run::clear_stop();
    let options = options(request);
    let song = match song(request) {
        Ok(song) => song,
        Err(error) => return json!({"outcome": run::FAILED, "error": error}),
    };
    if !song.audio.is_file() {
        return json!({"outcome": run::FAILED, "error": format!("No audio file at {}", song.audio.display())});
    }
    let separate = !options.no_separate;
    let model = run::model_name_with_melody(separate, options.melody);
    let out = options.out();
    if let Err(error) = std::fs::create_dir_all(&out) {
        return json!({"outcome": run::FAILED, "error": format!("{}: {error}", out.display())});
    }
    let mut session = Session::new(options.clone());
    let feature_result = if options.features {
        with_models(&options, |aligner| crate::features::extract(&song, &options, aligner, None))
    } else {
        Ok(PathBuf::new())
    };
    if options.features_only {
        return match feature_result {
            Ok(path) => {
                json!({"outcome": if options.dry_run { "to extract" } else { "features ready" }, "featuresFile": path})
            }
            Err(error) => json!({"outcome": run::FAILED, "error": error}),
        };
    }
    let job = match session.prepare(&song, &model, &out, None) {
        Ok(Prepared::Job(job)) => job,
        Ok(Prepared::Outcome(outcome)) => {
            return match feature_result {
                Ok(path) => {
                    json!({"outcome": outcome, "featuresFile": if options.features { Some(path) } else { None }})
                }
                Err(error) => json!({"outcome": run::FAILED, "timingOutcome": outcome, "error": error}),
            };
        }
        Err(error) => return json!({"outcome": run::FAILED, "error": error}),
    };
    if options.dry_run {
        return json!({"outcome": "to time", "file": job.target});
    }
    let aligned =
        with_models(&options, |aligner| aligner.align_full(&job, job.separate.unwrap_or(separate), options.melody));
    let result = aligned.and_then(|(lines, pitch, melody_key, bass, rhythm)| {
        run::write_with_stems(&job, &lines, pitch.as_ref(), melody_key.as_ref(), bass.as_ref(), rhythm.as_ref(), &model)
    });
    match result {
        Ok(message) => {
            let document = std::fs::read_to_string(&job.target)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .unwrap_or(Value::Null);
            match feature_result {
                Ok(path) => json!({"outcome": run::TIMED, "file": job.target, "message": message, "document": document,
                    "featuresFile": if options.features { Some(path) } else { None }}),
                Err(error) => {
                    json!({"outcome": run::FAILED, "timingOutcome": run::TIMED, "file": job.target, "error": error})
                }
            }
        }
        Err(error) => json!({"outcome": run::FAILED, "error": error}),
    }
}

/// A folder (and a playlist): the answer `{"code", "error"?}`.
pub fn time_folder(request: &Map<String, Value>, progress: Option<run::Progress>) -> Value {
    let options = options(request);
    let Some(folder) = string(request, "folder") else { return json!({"code": 2, "error": "no folder"}) };
    let playlist = string(request, "playlist").map(PathBuf::from);
    let missing = string(request, "missing").map(PathBuf::from);
    let mut session = Session::new(options.clone());
    run::clear_stop();
    let result = with_models(&options, |aligner| {
        run::run_batch(&mut session, aligner, Path::new(&folder), playlist.as_deref(), missing.as_deref(), progress)
    });
    match result {
        Ok(code) => json!({"code": code}),
        Err(error) => json!({"code": 2, "error": error}),
    }
}

fn parse(request: *const c_char) -> Result<Map<String, Value>, String> {
    if request.is_null() {
        return Err("no request".into());
    }
    // SAFETY: the caller hands a NUL-terminated string that lives for the call.
    let text = unsafe { CStr::from_ptr(request) }.to_str().map_err(|e| e.to_string())?;
    match serde_json::from_str(text).map_err(|e| e.to_string())? {
        Value::Object(map) => Ok(map),
        _ => Err("the request is not a JSON object".into()),
    }
}

fn answer(value: Value) -> *mut c_char {
    CString::new(value.to_string()).unwrap_or_default().into_raw()
}

fn guarded(f: impl FnOnce() -> Value, failed: impl FnOnce(String) -> Value) -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => answer(value),
        Err(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "velvet-align stopped unexpectedly".into());
            answer(failed(message))
        }
    }
}

/// Times one song from a JSON request (see `time_song`); a JSON answer to free with `velvet_align_free_string`.
///
/// # Safety
/// `request` is NULL or a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn velvet_align_time_song(request: *const c_char) -> *mut c_char {
    let failed = |error: String| json!({"outcome": run::FAILED, "error": error});
    guarded(|| parse(request).map_or_else(failed, |r| time_song(&r)), failed)
}

/// Times a folder (and a playlist) from a JSON request, calling `progress` as each song starts and ends; a JSON
/// answer to free with `velvet_align_free_string`.
///
/// # Safety
/// `request` is NULL or a NUL-terminated UTF-8 string; `progress`, when given, may be called with `context` from
/// this thread until the call returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn velvet_align_time_folder(
    request: *const c_char,
    progress: ProgressCallback,
    context: *mut c_void,
) -> *mut c_char {
    let failed = |error: String| json!({"code": 2, "error": error});
    guarded(
        || {
            let request = match parse(request) {
                Ok(r) => r,
                Err(e) => return failed(e),
            };
            let mut hook = |number: usize, total: usize, song: &str, outcome: Option<&str>| {
                if let Some(callback) = progress {
                    let song = CString::new(song.replace('\0', "")).unwrap_or_default();
                    let outcome = outcome.map(|o| CString::new(o).unwrap_or_default());
                    // SAFETY: the caller's hook, with strings that live for the call.
                    unsafe {
                        callback(
                            context,
                            number,
                            total,
                            song.as_ptr(),
                            outcome.as_ref().map_or(std::ptr::null(), |o| o.as_ptr()),
                        )
                    };
                }
            };
            time_folder(&request, Some(&mut hook))
        },
        failed,
    )
}

/// A file's Chromaprint fingerprint (see [`crate::chromaprint`]). Request: `{"audio": path, "seconds"?: number}`,
/// the first `seconds` (default 120, as `fpcalc`; 0 for the whole file). Answer: `{"fingerprint": [raw
/// sub-fingerprints], "compressed": what fpcalc prints, "duration": the whole file in seconds}` or `{"error"}`.
pub fn fingerprint(request: &Map<String, Value>) -> Value {
    let Some(audio) = string(request, "audio") else { return json!({"error": "no audio"}) };
    let seconds = match request.get("seconds").and_then(Value::as_f64) {
        Some(s) if s <= 0.0 => None,
        Some(s) => Some(s),
        None => Some(120.0),
    };
    #[cfg(feature = "models")]
    {
        match crate::chromaprint::fingerprint_file(Path::new(&audio), seconds) {
            Ok((raw, duration)) => json!({
                "fingerprint": raw,
                "compressed": crate::chromaprint::compress(&raw, crate::chromaprint::ALGORITHM),
                "duration": duration,
            }),
            Err(error) => json!({"error": error}),
        }
    }
    #[cfg(not(feature = "models"))]
    {
        let _ = (audio, seconds);
        json!({"error": "this velvet-align was built without audio decoding (the models feature)"})
    }
}

/// Fingerprints an audio file from a JSON request (see `fingerprint`); a JSON answer to free with
/// `velvet_align_free_string`. It doesn't wait for a song or folder being timed on another thread.
///
/// # Safety
/// `request` is NULL or a NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn velvet_align_fingerprint(request: *const c_char) -> *mut c_char {
    let failed = |error: String| json!({"error": error});
    guarded(|| parse(request).map_or_else(failed, |r| fingerprint(&r)), failed)
}

/// Asks the `velvet_align_time_folder` call in progress (on another thread) to stop soon: before the next song, or
/// part way through the one it's on, between pieces of Demucs or wav2vec2 work. That call then answers `{"code": 3}`
/// and the songs it didn't get to are timed by the next call. A stop asked for with no call running is dropped when
/// the next call starts.
#[unsafe(no_mangle)]
pub extern "C" fn velvet_align_stop() {
    run::request_stop();
}

/// This library's version, a static string (not to be freed).
#[unsafe(no_mangle)]
pub extern "C" fn velvet_align_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// Frees a string this library returned.
///
/// # Safety
/// `string` is NULL or a string from this library, freed once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn velvet_align_free_string(string: *mut c_char) {
    if !string.is_null() {
        // SAFETY: made by CString::into_raw in `answer`.
        drop(unsafe { CString::from_raw(string) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_and_free(ptr: *mut c_char) -> Value {
        assert!(!ptr.is_null());
        let value: Value = serde_json::from_str(unsafe { CStr::from_ptr(ptr) }.to_str().unwrap()).unwrap();
        unsafe { velvet_align_free_string(ptr) };
        value
    }

    fn call(request: &str) -> Value {
        let request = CString::new(request).unwrap();
        decode_and_free(unsafe { velvet_align_time_song(request.as_ptr()) })
    }

    fn call_folder(request: &str, progress: ProgressCallback, context: *mut c_void) -> Value {
        let request = CString::new(request).unwrap();
        decode_and_free(unsafe { velvet_align_time_folder(request.as_ptr(), progress, context) })
    }

    #[test]
    fn bad_requests_answer_with_an_error() {
        assert_eq!(call("not json")["outcome"], "failed");
        assert_eq!(call("{}")["error"], "no audio");
        assert!(call(r#"{"audio": "/no/such/file.m4a"}"#)["error"].as_str().unwrap().starts_with("No audio file"));
    }

    #[test]
    fn null_invalid_utf8_and_non_object_json_are_rejected_safely() {
        unsafe { velvet_align_free_string(std::ptr::null_mut()) };

        let song_null = decode_and_free(unsafe { velvet_align_time_song(std::ptr::null()) });
        assert_eq!(song_null["outcome"], "failed");
        assert_eq!(song_null["error"], "no request");

        let folder_null =
            decode_and_free(unsafe { velvet_align_time_folder(std::ptr::null(), None, std::ptr::null_mut()) });
        assert_eq!(folder_null["code"], 2);
        assert_eq!(folder_null["error"], "no request");

        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let song_utf8 = decode_and_free(unsafe { velvet_align_time_song(bad_utf8.as_ptr().cast()) });
        assert_eq!(song_utf8["outcome"], "failed");
        assert!(!song_utf8["error"].as_str().unwrap().is_empty());

        let folder_utf8 =
            decode_and_free(unsafe { velvet_align_time_folder(bad_utf8.as_ptr().cast(), None, std::ptr::null_mut()) });
        assert_eq!(folder_utf8["code"], 2);

        for non_obj in ["[]", "123", r#""hello""#, "true"] {
            assert_eq!(call(non_obj)["error"], "the request is not a JSON object");
            assert_eq!(call_folder(non_obj, None, std::ptr::null_mut())["error"], "the request is not a JSON object");
        }
        assert_eq!(call_folder("{}", None, std::ptr::null_mut())["error"], "no folder");
    }

    #[test]
    fn guarded_catches_string_str_and_other_panics() {
        let failed = |error: String| json!({"outcome": "failed", "error": error});
        let from_string = decode_and_free(guarded(|| panic!("{}", format!("owned {}", 7)), failed));
        assert_eq!(from_string["error"], "owned 7");

        let from_str = decode_and_free(guarded(|| panic!("borrowed panic"), failed));
        assert_eq!(from_str["error"], "borrowed panic");

        let from_other = decode_and_free(guarded(|| std::panic::panic_any(99usize), failed));
        assert_eq!(from_other["error"], "velvet-align stopped unexpectedly");
    }

    #[test]
    fn time_song_and_time_folder_invoke_progress_callback_and_strip_interior_nuls() {
        type Event = (usize, usize, String, Option<String>);
        unsafe extern "C" fn record_progress(
            context: *mut c_void,
            number: usize,
            total: usize,
            song: *const c_char,
            outcome: *const c_char,
        ) {
            let events = unsafe { &mut *(context as *mut Vec<Event>) };
            let song = unsafe { CStr::from_ptr(song) }.to_str().unwrap().to_string();
            let outcome = if outcome.is_null() {
                None
            } else {
                Some(unsafe { CStr::from_ptr(outcome) }.to_str().unwrap().to_string())
            };
            events.push((number, total, song, outcome));
        }

        let dir = tempfile::tempdir().unwrap();
        let set = dir.path().join("Set");
        let lyrics = dir.path().join("Lyrics");
        let out = dir.path().join("Timing");
        std::fs::create_dir_all(&set).unwrap();
        std::fs::create_dir_all(&lyrics).unwrap();
        let audio = set.join("4uLU6hMCjMI75M1A2tKUQC.m4a");
        std::fs::write(&audio, b"").unwrap();
        std::fs::write(lyrics.join("4uLU6hMCjMI75M1A2tKUQC.txt"), "Hello world\n").unwrap();

        // Single-song dry run and missing-lyrics outcomes through velvet_align_time_song.
        let dry_req = json!({
            "audio": audio,
            "lines": ["Hello world"],
            "out": out,
            "noAudiencekit": true,
            "noMusicbrainz": true,
            "dryRun": true,
        });
        let dry_ans = call(&dry_req.to_string());
        assert_eq!(dry_ans["outcome"], "to time");
        assert!(dry_ans["file"].as_str().unwrap().ends_with(".json"));

        let empty_lyrics = dir.path().join("EmptyLyrics");
        std::fs::create_dir_all(&empty_lyrics).unwrap();
        let no_lyrics_req = json!({
            "audio": audio,
            "title": "Unmatched",
            "lyricsFolder": empty_lyrics,
            "out": out,
            "musixmatchKey": "",
            "noAudiencekit": true,
            "noMusicbrainz": true,
        });
        assert_eq!(call(&no_lyrics_req.to_string())["outcome"], "no lyrics");

        // Folder run with a playlist containing an interior NUL byte in the track title.
        let playlist = dir.path().join("playlist.json");
        std::fs::write(
            &playlist,
            r#"[{"spotifyTrackId": "4uLU6hMCjMI75M1A2tKUQC", "title": "Null\u0000Song", "artist": "Singer"}]"#,
        )
        .unwrap();
        let mut events: Vec<Event> = Vec::new();
        let folder_req = json!({
            "folder": set,
            "playlist": playlist,
            "lyricsFolder": lyrics,
            "out": out,
            "noAudiencekit": true,
            "noMusicbrainz": true,
            "dryRun": true,
        });
        let ans = call_folder(&folder_req.to_string(), Some(record_progress), (&mut events as *mut Vec<Event>).cast());
        assert_eq!(ans["code"], 0);
        assert_eq!(
            events,
            vec![(1, 1, "Singer - NullSong".into(), None), (1, 1, "Singer - NullSong".into(), Some("to time".into())),]
        );
    }

    #[test]
    fn the_version_is_the_crate_version() {
        let version = unsafe { CStr::from_ptr(velvet_align_version()) };
        assert_eq!(version.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn requests_carry_the_words() {
        let request: Map<String, Value> =
            serde_json::from_str(r#"{"audio": "a.m4a", "lines": ["one", "two"], "times": [1.5]}"#).unwrap();
        let song = song(&request).unwrap();
        let words = song.words.unwrap();
        assert_eq!(words.times, [Some(1.5), None]);
        assert!(words.venue_owned);
    }
}
