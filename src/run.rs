//! Timing songs: one song's identity, words and timing file (`prepare`), the alignment (`Aligner`), writing the
//! Velvet JSON (`write`), and a night's set or a whole library (`run_batch`). The command line, the background agent
//! and the C library for Velvet Display and Arbiter all come through here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Value, json};

use crate::library::{Library, apply_identity, unix_now};
use crate::lyrics::{self, Lyrics};
use crate::proxy::{Cached, Proxy};
use crate::timing::{self, Line, Recording, WorkLink};
use crate::{batch, identity, musicbrainz, redo, text};

/// What became of one song.
pub const TIMED: &str = "timed";
pub const CACHED: &str = "already timed";
pub const NO_LYRICS: &str = "no lyrics";
pub const NO_AUDIO: &str = "no audio";
pub const FAILED: &str = "failed";
/// Words asked of AudienceKit through Velvet Display, not here yet.
pub const REQUESTED: &str = "words asked for";
/// Stopped part way by [`request_stop`] (Velvet Display started playing): not failed, timed on the next run.
pub const STOPPED: &str = "stopped";

static STOP: AtomicBool = AtomicBool::new(false);

/// Asks the run in progress to stop as soon as it can: between songs, and between the Demucs and wav2vec2 pieces of
/// the song it's on (a few seconds at most). Velvet Display asks when it starts playing music, so timing never takes
/// the CPU from the room (Rick 2026-12-07). Nothing about the song it was on is written; the next run times it.
pub fn request_stop() {
    STOP.store(true, Ordering::SeqCst);
}

/// Whether a stop was asked for since the run began.
pub fn stopping() -> bool {
    STOP.load(Ordering::SeqCst)
}

/// A new run starts unstopped.
pub fn clear_stop() {
    STOP.store(false, Ordering::SeqCst);
}

/// An error that ends the song when a stop was asked for; check it between expensive steps.
pub fn check_stop() -> Result<(), String> {
    if stopping() { Err(STOPPED.into()) } else { Ok(()) }
}

pub const SEPARATOR: &str = "htdemucs";
pub const ACOUSTIC_MODEL: &str = "wav2vec2-large-robust-ft-libri-960h";

/// The Mac App Store build of Velvet Display keeps its folders in its container.
pub fn default_folder(name: &str) -> PathBuf {
    let home = dirs::home_dir().unwrap_or_default();
    let container =
        home.join("Library/Containers/com.audiencekit.Velvet/Data/Library/Application Support/Velvet Display");
    let base = if container.exists() { container } else { home.join("Library/Application Support/Velvet Display") };
    base.join(name)
}

/// The model string the timing file records (and its cache key includes): changing the models makes a new file.
pub fn model_name(separate: bool) -> String {
    model_name_with_melody(separate, false)
}

pub fn model_name_with_melody(separate: bool, melody: bool) -> String {
    let mut parts = vec![format!("velvet-align/{}", env!("CARGO_PKG_VERSION"))];
    if separate {
        parts.push(SEPARATOR.into());
    }
    parts.push(ACOUSTIC_MODEL.into());
    if text::cmudict().is_some() {
        parts.push("cmudict".into());
    }
    if melody {
        parts.push("key-c-yin-original/3".into());
    }
    parts.join(" ")
}

/// One song to time: its audio file and what's known of it before its tags are read.
#[derive(Clone, Debug, Default)]
pub struct Song {
    pub audio: PathBuf,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub isrc: Option<String>,
    pub mbid: Option<String>,
    pub spotify_track_ids: Vec<String>,
    pub works: Vec<String>,
    pub lyrics: Option<PathBuf>,
    /// Words handed over directly (the C library's callers), instead of a file.
    pub words: Option<Lyrics>,
}

#[derive(Debug)]
pub struct Job {
    pub recording: Recording,
    pub works: Vec<WorkLink>,
    pub words: Lyrics,
    pub target: PathBuf,
    pub audio: PathBuf,
    /// A redo of a timing the venue marked as bad: the separation setting to use instead, and the request to clear.
    pub separate: Option<bool>,
    pub redo: Option<redo::Request>,
}

/// Why a song needs no aligning: one of the outcomes above.
pub enum Prepared {
    Job(Box<Job>),
    Outcome(&'static str),
}

/// The settings of a run (the command line's flags).
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub lyrics_folder: Option<PathBuf>,
    pub musixmatch_key: Option<String>,
    pub no_audiencekit: bool,
    pub musicbrainz_dsn: Option<String>,
    pub musicbrainz_server: Option<String>,
    pub no_musicbrainz: bool,
    pub out: Option<PathBuf>,
    pub device: String,
    pub no_separate: bool,
    pub force: bool,
    pub models: Option<PathBuf>,
    pub dry_run: bool,
    pub melody: bool,
    pub features: bool,
    pub features_only: bool,
    pub no_embeddings: bool,
    pub sound_models: Vec<String>,
}

impl Options {
    pub fn sound_models(&self) -> Vec<String> {
        if self.no_embeddings {
            return vec![];
        }
        if self.sound_models.iter().any(|s| s == "all") {
            return ["clap2", "beats", "musicfm", "clap"].map(String::from).to_vec();
        }
        if self.sound_models.is_empty() { vec!["beats".into()] } else { self.sound_models.clone() }
    }
    pub fn out(&self) -> PathBuf {
        self.out.clone().unwrap_or_else(|| default_folder("Timing"))
    }
}

/// Timed lines paired with optional vocal pitch contour and melody key metadata.
pub type Aligned = (Vec<Line>, Option<timing::Pitch>, Option<timing::MelodyKey>);
/// Timed lines paired with vocal pitch, melody key, bassline pitch, and drums rhythm.
pub type AlignedFull =
    (Vec<Line>, Option<timing::Pitch>, Option<timing::MelodyKey>, Option<timing::Pitch>, Option<timing::Rhythm>);

/// The aligner: per-line timing for a job's words in its audio. The models live behind it, loaded once for however
/// many songs.
pub trait Aligner {
    /// Native measurements independent of lyrics; implementations may reuse the vocal stem for alignment.
    fn features(
        &mut self,
        _audio: &Path,
        _separate: bool,
        _models: &[String],
        _cached: Option<&Value>,
    ) -> Result<Value, String> {
        Err("this build has no audio feature extractor (build with --features models)".into())
    }
    fn lines(&mut self, job: &Job, separate: bool) -> Result<Vec<Line>, String>;

    fn align(&mut self, job: &Job, separate: bool) -> Result<(Vec<Line>, Option<timing::Pitch>), String> {
        Ok((self.lines(job, separate)?, None))
    }

    fn align_with_melody(&mut self, job: &Job, separate: bool, melody: bool) -> Result<Aligned, String> {
        let _ = melody;
        let (lines, pitch) = self.align(job, separate)?;
        Ok((lines, pitch, None))
    }

    fn align_full(&mut self, job: &Job, separate: bool, melody: bool) -> Result<AlignedFull, String> {
        let (lines, pitch, melody_key) = self.align_with_melody(job, separate, melody)?;
        Ok((lines, pitch, melody_key, None, None))
    }
}

/// Lines from aligned characters, with each line checked against the next line's time.
pub fn timed_lines(words: &Lyrics, aligned: &[Vec<timing::CharTime>]) -> Vec<Line> {
    words
        .lines
        .iter()
        .zip(aligned)
        .enumerate()
        .map(|(i, (line, chars))| {
            let following = words.times[i + 1..].iter().find_map(|t| *t);
            let mut timed = timing::syllable_line(line, chars, words.times[i], following, None);
            timed.syllables = timing::display_points(timed.syllables);
            timed
        })
        .collect()
}

/// Everything the run keeps between songs: the MusicBrainz client, the proxy, the library of a sweep.
pub struct Session {
    pub options: Options,
    pub client: Option<musicbrainz::Client>,
    pub proxy: Proxy,
}

impl Session {
    pub fn new(options: Options) -> Session {
        let proxy = Proxy::new(default_folder("Lyrics Requests"), default_folder("Lyrics Cache"));
        Session { options, client: None, proxy }
    }

    /// The recording's MusicBrainz ID and works from MusicBrainz's web service (asked once per file in a sweep),
    /// unless a local mirror or `--no-musicbrainz` says otherwise.
    fn identify(&mut self, song: &Song, recording: &mut Recording, library: Option<&mut Library>) -> Vec<WorkLink> {
        if self.options.no_musicbrainz || self.options.musicbrainz_dsn.is_some() {
            return vec![];
        }
        if let Some(known) = library.as_ref().and_then(|l| l.identity(&song.audio)) {
            return apply_identity(&known, recording).1;
        }
        let server = self.options.musicbrainz_server.clone();
        let client = self.client.get_or_insert_with(|| musicbrainz::Client::new(server.as_deref()));
        match musicbrainz::identify(recording, client) {
            Ok(found) => {
                let (method, works) = found.map_or((None, vec![]), |(m, w)| (Some(m), w));
                if let Some(library) = library {
                    library.remember_identity(&song.audio, method.as_deref(), recording, &works);
                }
                works
            }
            Err(error) => {
                // MusicBrainz is optional, and asked again next time.
                eprintln!("MusicBrainz: {error}");
                vec![]
            }
        }
    }

    /// The song's identity, words and timing file, without the models: a Job to align, or why there's nothing to.
    pub fn prepare(
        &mut self,
        song: &Song,
        model: &str,
        out: &Path,
        mut library: Option<&mut Library>,
    ) -> Result<Prepared, String> {
        let mut recording = Recording {
            title: song.title.clone().unwrap_or_default(),
            artist: song.artist.clone(),
            album: song.album.clone(),
            isrc: song.isrc.clone(),
            musicbrainz_recording_id: song.mbid.clone(),
            spotify_track_ids: song.spotify_track_ids.iter().map(|s| s.replace("spotify:track:", "")).collect(),
            ..Default::default()
        };
        identity::read_tags(&song.audio, &mut recording);
        if recording.title.is_empty() {
            recording.title = song.audio.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        }
        let (fingerprint, duration) = identity::fingerprint(&song.audio);
        recording.fingerprint = fingerprint;
        if recording.duration.is_none() {
            recording.duration = duration.filter(|d| *d > 0.0);
        }
        let mut works: Vec<WorkLink> = song.works.iter().map(|s| WorkLink::parse(s)).collect::<Result<_, _>>()?;
        let before = recording.clone();
        let found_works = self.identify(song, &mut recording, library.as_deref_mut());
        if works.is_empty() {
            works = found_works;
        }
        if let Some(dsn) = &self.options.musicbrainz_dsn
            && works.is_empty()
        {
            match identity::musicbrainz_lookup(dsn, &mut recording) {
                Ok(found) => works = found,
                Err(error) => eprintln!("MusicBrainz mirror: {error}"),
            }
        }

        let mut words = song.words.clone();
        if words.is_none()
            && let Some(path) = &song.lyrics
        {
            words = Some(lyrics::from_file(path)?);
        }
        if words.is_none() {
            let folder = self.options.lyrics_folder.clone().unwrap_or_else(|| default_folder("Lyrics"));
            words = lyrics::from_folder(
                &folder,
                Some(&recording.title),
                recording.artist.as_deref(),
                &recording.spotify_track_ids,
            );
        }
        if words.is_none() {
            words = lyrics::from_musixmatch(
                &recording.title,
                recording.artist.as_deref(),
                recording.duration,
                self.options.musixmatch_key.as_deref(),
            );
        }
        if words.is_none() && !self.options.no_audiencekit {
            match self.proxy.cached(&recording) {
                Some(Cached::Words(found)) => words = Some(found),
                Some(Cached::None) => {}
                None => {
                    if self.proxy.request(&recording) {
                        return Ok(Prepared::Outcome(REQUESTED));
                    }
                }
            }
        }
        let Some(words) = words.filter(|w| !w.lines.is_empty()) else { return Ok(Prepared::Outcome(NO_LYRICS)) };
        for work in &mut works {
            if work.lyrics.as_deref().is_none_or(str::is_empty) {
                work.lyrics = Some(format!("{}:{}", words.source, text::lyric_version(&words.lines)));
            }
        }
        if let Some(request) = redo::find(out, &recording) {
            // The venue marked this song's timing as bad (Velvet Display's Bad Timing): time it the other way.
            let separate = request.separate(!self.options.no_separate, SEPARATOR);
            let target = out.join(timing::file_name(&recording, &words.lines, &model_name(separate)));
            return Ok(Prepared::Job(Box::new(Job {
                recording,
                works,
                words,
                target,
                audio: song.audio.clone(),
                separate: Some(separate),
                redo: Some(request),
            })));
        }
        let target = out.join(timing::file_name(&recording, &words.lines, model));
        if !self.options.force && !target.exists() && recording.key() != before.key() {
            relabel(&out.join(timing::file_name(&before, &words.lines, model)), &target, &recording);
        }
        if !self.options.force
            && let Ok(bytes) = std::fs::read(&target)
            && let Ok(doc) = serde_json::from_slice::<Value>(&bytes)
            && doc.is_object()
            && (doc["qualityVersion"] == 2 || doc.get("alignmentInput").is_none())
            && words.matches_cache(&doc)
        {
            if let Some(library) = library {
                library.update(&song.audio, &[("timed", json!(file_name_of(&target)))]);
            }
            return Ok(Prepared::Outcome(CACHED));
        }
        Ok(Prepared::Job(Box::new(Job {
            recording,
            works,
            words,
            target,
            audio: song.audio.clone(),
            separate: None,
            redo: None,
        })))
    }
}

fn file_name_of(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// A song timed before MusicBrainz knew it keeps its timing: the file takes the recording's new identity (its MBID,
/// so Velvet Display can share it) and the name that goes with it, instead of the song being timed again.
pub fn relabel(earlier: &Path, target: &Path, recording: &Recording) {
    let Ok(content) = std::fs::read_to_string(earlier) else { return };
    let Ok(mut document) = serde_json::from_str::<Value>(&content) else { return };
    let known = document.get("recording").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut merged = known.clone();
    if let Value::Object(new) = recording.to_json() {
        merged.extend(new);
    }
    let mut ids: Vec<String> = known
        .get("spotifyTrackIds")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|i| i.as_str().map(String::from)).collect())
        .unwrap_or_default();
    ids.extend(recording.spotify_track_ids.iter().cloned());
    ids.sort();
    ids.dedup();
    if !ids.is_empty() {
        merged.insert("spotifyTrackIds".into(), json!(ids));
    }
    document["recording"] = Value::Object(merged);
    if crate::atomic::write(target, document.to_string()).is_err() {
        return;
    }
    let _ = std::fs::remove_file(earlier);
    let ttml = earlier.with_extension("ttml");
    if ttml.exists() {
        let _ = std::fs::rename(ttml, target.with_extension("ttml"));
    }
}

/// Writes the timing file (and the TTML copy for the venue's own words); what to print.
pub fn write(job: &Job, lines: &[Line], model: &str) -> Result<String, String> {
    write_with_extras(job, lines, None, None, model)
}

/// Writes the timing file with optional vocal pitch contour; what to print.
pub fn write_with_pitch(
    job: &Job,
    lines: &[Line],
    pitch: Option<&timing::Pitch>,
    model: &str,
) -> Result<String, String> {
    write_with_extras(job, lines, pitch, None, model)
}

/// Writes the timing file with optional experimental Key of C melody annotations; what to print.
pub fn write_with_melody(
    job: &Job,
    lines: &[Line],
    model: &str,
    melody: Option<&timing::MelodyKey>,
) -> Result<String, String> {
    write_with_extras(job, lines, None, melody, model)
}

/// Writes the timing file with optional vocal pitch contour and melody annotations; what to print.
pub fn write_with_extras(
    job: &Job,
    lines: &[Line],
    pitch: Option<&timing::Pitch>,
    melody: Option<&timing::MelodyKey>,
    model: &str,
) -> Result<String, String> {
    write_with_stems(job, lines, pitch, melody, None, None, model)
}

/// Writes the timing file with vocal pitch, melody key, bassline, and rhythm metadata; what to print.
pub fn write_with_stems(
    job: &Job,
    lines: &[Line],
    pitch: Option<&timing::Pitch>,
    melody: Option<&timing::MelodyKey>,
    bass: Option<&timing::Pitch>,
    rhythm: Option<&timing::Rhythm>,
    model: &str,
) -> Result<String, String> {
    let model =
        job.separate.map(|sep| model_name_with_melody(sep, melody.is_some())).unwrap_or_else(|| model.to_string());
    let mut document = timing::document_with_stems(
        &job.recording,
        &job.works,
        &job.words.lines,
        lines,
        pitch,
        melody,
        bass,
        rhythm,
        &model,
    );
    document["alignmentInput"] = json!(job.words.input_hash());
    if job.words.source == "audiencekit" {
        document["fromAudienceKit"] = json!(true);
    }
    if let Some(out) = job.target.parent() {
        crate::features::attach_to_timing(&mut document, &job.audio, out);
    }
    // JSON is the cache hit marker, so publish it only after any companion file.
    if job.words.venue_owned {
        let ttml = timing::ttml(&job.words.lines, lines, Some(&job.recording.title), job.recording.artist.as_deref());
        crate::atomic::write(&job.target.with_extension("ttml"), ttml).map_err(|e| e.to_string())?;
    }
    crate::atomic::write(&job.target, document.to_string()).map_err(|e| format!("{}: {e}", job.target.display()))?;
    if let Some(request) = &job.redo {
        request.done();
    }
    let quality = timing::Quality::measure(lines);
    let score = match quality.quality_score {
        Some(score) => format!(
            "quality {score}/100{}, {} mismatch, {} drift",
            if quality.poor_quality == Some(true) { " (poor)" } else { "" },
            quality.mismatch_lines,
            quality.drift_lines
        ),
        None => "quality unavailable".into(),
    };
    let redo = match (job.redo.is_some(), job.separate) {
        (true, Some(true)) => "Timed again against the vocal stem: ",
        (true, _) => "Timed again against the whole mix: ",
        _ => "",
    };
    let key_note = melody.map(|m| format!(" [{} -> {}]", m.detected_key, m.target_key)).unwrap_or_default();
    Ok(format!("{redo}Timed {} lines{key_note}, {score}: {}", quality.sung_lines, job.target.display()))
}

/// `run_batch`'s answer when [`request_stop`] ended it early.
pub const STOPPED_CODE: i32 = 3;

/// The progress hook: (number, total, song, outcome when it's done).
pub type Progress<'a> = &'a mut dyn FnMut(usize, usize, &str, Option<&str>);

/// A night's set: every song in the folder, or the playlist's songs found there, one after another with the models
/// loaded once. A song that fails is reported and the rest go on. 1 when any failed.
pub fn run_batch(
    session: &mut Session,
    aligner: &mut dyn Aligner,
    folder: &Path,
    playlist: Option<&Path>,
    missing_csv: Option<&Path>,
    mut progress: Option<Progress>,
) -> Result<i32, String> {
    if !folder.is_dir() {
        return Err(format!("No folder at {}", folder.display()));
    }
    let files = batch::audio_files(folder);
    let (songs, missing) = match playlist {
        Some(playlist) => {
            let tracks = batch::read_playlist(playlist)?;
            if tracks.is_empty() {
                return Err(format!("No tracks in {}", playlist.display()));
            }
            batch::match_tracks(&tracks, &files)
        }
        None => (files.iter().map(|f| batch::song_from_file(f)).collect(), vec![]),
    };
    if let (Some(path), Some(_)) = (missing_csv, playlist) {
        batch::write_missing(path, &missing)?;
    }
    let separate = !session.options.no_separate;
    let melody = session.options.melody;
    let model = model_name_with_melody(separate, melody);
    let out = session.options.out();
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let mut library = Library::open(&out);
    let local = lyrics::Folder::new(&session.options.lyrics_folder.clone().unwrap_or_else(|| default_folder("Lyrics")));
    let mut results: HashMap<String, Vec<String>> = HashMap::new();
    let mut requested: Vec<Song> = vec![];
    let identifying = !(session.options.no_musicbrainz || session.options.musicbrainz_dsn.is_some());
    let mut feature_failures = std::collections::HashSet::new();
    let mut feature_done = std::collections::HashSet::new();

    let mut one = |session: &mut Session,
                   library: &mut Library,
                   number: usize,
                   song: &Song,
                   total: usize,
                   progress: &mut Option<Progress>|
     -> String {
        let name = batch::song_label(song);
        if let Some(p) = progress.as_mut() {
            p(number, total, &name, None);
        }
        if session.options.features && !feature_done.contains(&song.audio) {
            eprintln!("[{number}/{total}] Audio features: {name}");
            match crate::features::extract(song, &session.options, aligner, Some(library)) {
                Ok(_) => {
                    feature_done.insert(song.audio.clone());
                }
                Err(error) => {
                    eprintln!("[{number}/{total}] {name}: audio features failed: {error}");
                    feature_failures.insert(song.audio.clone());
                }
            }
        }
        let outcome: String = (|| -> Result<String, String> {
            if session.options.features_only {
                return Ok(if feature_failures.contains(&song.audio) {
                    FAILED
                } else if session.options.dry_run {
                    "to extract"
                } else {
                    "features ready"
                }
                .into());
            }
            let skipped = if session.options.force {
                None
            } else {
                library.skip_if_current(&song.audio, &out, identifying, &model, |doc| {
                    if doc.get("alignmentInput").is_some() && doc["qualityVersion"] != 2 {
                        return false;
                    }
                    let r = &doc["recording"];
                    let ids: Vec<String> = serde_json::from_value(r["spotifyTrackIds"].clone()).unwrap_or_default();
                    if let Some(words) = local.lookup(r["title"].as_str(), r["artist"].as_str(), &ids) {
                        return words.matches_cache(doc);
                    }
                    if !session.options.no_audiencekit
                        && doc["fromAudienceKit"] == true
                        && let Ok(recording) = serde_json::from_value::<Recording>(r.clone())
                        && let Some(Cached::Words(words)) = session.proxy.cached(&recording)
                    {
                        return words.matches_cache(doc);
                    }
                    true
                })
            };
            if let Some(skipped) = skipped {
                return Ok(skipped.to_string());
            }
            match session.prepare(song, &model, &out, Some(library))? {
                Prepared::Outcome(outcome) => {
                    if outcome == NO_LYRICS {
                        library.update(&song.audio, &[("no_lyrics", json!(unix_now() as i64))]);
                    }
                    Ok(outcome.to_string())
                }
                Prepared::Job(_) if session.options.dry_run => Ok("to time".into()),
                Prepared::Job(job) => {
                    eprintln!("[{number}/{total}] {name}");
                    let (lines, pitch, melody_key, bass, rhythm) =
                        aligner.align_full(&job, job.separate.unwrap_or(separate), melody)?;
                    println!(
                        "{}",
                        write_with_stems(
                            &job,
                            &lines,
                            pitch.as_ref(),
                            melody_key.as_ref(),
                            bass.as_ref(),
                            rhythm.as_ref(),
                            &model
                        )?
                    );
                    library.update(
                        &song.audio,
                        &[("timed", json!(file_name_of(&job.target))), ("requested_model", json!(model))],
                    );
                    Ok(TIMED.into())
                }
            }
        })()
        .unwrap_or_else(|error| {
            if stopping() {
                return STOPPED.into();
            }
            // One bad file mustn't stop the night's set.
            eprintln!("[{number}/{total}] {name}: {error}");
            FAILED.into()
        });
        if let Err(error) = library.save() {
            eprintln!("Couldn't save what the sweep knows: {error}");
        }
        if let Some(p) = progress.as_mut() {
            p(number, total, &name, Some(&outcome));
        }
        outcome
    };

    for (i, song) in songs.iter().enumerate() {
        if stopping() {
            break;
        }
        let outcome = one(session, &mut library, i + 1, song, songs.len(), &mut progress);
        if outcome == REQUESTED {
            requested.push(song.clone());
        } else {
            results.entry(outcome).or_default().push(batch::song_label(song));
        }
    }
    if stopping() {
        eprintln!("Stopped: Velvet Display is playing. The rest are timed on the next run.");
        return Ok(STOPPED_CODE);
    }
    if !requested.is_empty() && !session.options.dry_run {
        // Velvet Display answers the requests while it runs; then the songs whose words came are timed.
        eprintln!("Waiting for AudienceKit's words for {} songs, through Velvet Display…", requested.len());
        session.proxy.wait(Duration::from_secs(60 + 3 * requested.len() as u64));
        for (i, song) in requested.iter().enumerate() {
            if stopping() {
                return Ok(STOPPED_CODE);
            }
            let outcome = one(session, &mut library, i + 1, song, requested.len(), &mut progress);
            results.entry(outcome).or_default().push(batch::song_label(song));
        }
    } else {
        for song in &requested {
            results.entry(REQUESTED.into()).or_default().push(batch::song_label(song));
        }
    }
    for track in &missing {
        results.entry(NO_AUDIO.into()).or_default().push(batch::track_label(track));
    }
    println!("{}", batch::summary(&results, session.options.dry_run));
    if !feature_failures.is_empty() {
        eprintln!("Audio feature extraction failed for {} file(s).", feature_failures.len());
    }
    Ok(if !feature_failures.is_empty() || results.get(FAILED).is_some_and(|f| !f.is_empty()) { 1 } else { 0 })
}
