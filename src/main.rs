//! velvet-align: times a song's lyrics syllable by syllable from an audio file the venue owns, on this Mac, and
//! writes the Velvet JSON timing file into Velvet Display's Timing folder.
//!
//!     velvet-align --audio "Song.m4a" --title "Song" --artist "Artist" --lyrics-folder ".../Lyrics" --out ".../Timing"
//!
//! A night's whole set at once: every audio file in a folder, or a playlist's tracks matched to the audio files in a
//! folder (`--playlist`, a CSV or JSON track list), skipping songs already timed:
//!
//!     velvet-align --folder ~/Music/Tonight --playlist "Sunday Set.csv"
//!
//! A file's Chromaprint fingerprint, without `fpcalc`:
//!
//!     velvet-align --fingerprint "Song.flac"

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{ArgGroup, Parser};
use velvet_align::run::{self, Options, Prepared, Session, Song};
use velvet_align::{agent, text};

#[derive(Parser, Debug)]
#[command(
    name = "velvet-align",
    version,
    about = "Times a song's lyrics syllable by syllable from an audio file the venue owns, on this Mac."
)]
#[command(group(ArgGroup::new("source").required(true)
    .args(["audio", "folder", "watch", "install_agent", "uninstall_agent", "fingerprint", "quality"])))]
struct Args {
    /// report timing files in this folder as JSON, lowest score first, without loading the models
    #[arg(long, value_name = "TIMING_FOLDER")]
    quality: Option<PathBuf>,
    /// the song, from a file the venue owns
    #[arg(long)]
    audio: Option<PathBuf>,
    /// time every audio file in this folder (and its subfolders), skipping songs already timed
    #[arg(long)]
    folder: Option<PathBuf>,
    /// run in the background, timing the folders Velvet Display hands over (its Time These Songs button) and songs
    /// marked as badly timed
    #[arg(long)]
    watch: bool,
    /// start --watch now and at every login (a launchd agent), so Velvet Display can time folders
    #[arg(long)]
    install_agent: bool,
    /// stop and remove that launchd agent
    #[arg(long)]
    uninstall_agent: bool,
    /// print this audio file's Chromaprint fingerprint as JSON (raw sub-fingerprints, the compressed form fpcalc
    /// prints, and the duration), made in process: no fpcalc needed
    #[arg(long)]
    fingerprint: Option<PathBuf>,
    /// with --fingerprint: seconds from the start to fingerprint (0 for the whole file)
    #[arg(long, default_value_t = 120.0)]
    length: f64,
    /// with --folder: only this playlist's tracks, in its order, matched to the folder's files; a CSV (Exportify's
    /// columns) or JSON track list with Spotify IDs, titles, artists, ISRCs
    #[arg(long)]
    playlist: Option<PathBuf>,
    /// with --playlist: write the tracks that have no audio file in the folder to this CSV
    #[arg(long)]
    missing: Option<PathBuf>,
    /// with --folder: say what would be timed, without loading the models
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    title: Option<String>,
    #[arg(long)]
    artist: Option<String>,
    #[arg(long)]
    album: Option<String>,
    #[arg(long)]
    isrc: Option<String>,
    /// MusicBrainz recording ID
    #[arg(long)]
    mbid: Option<String>,
    /// a Spotify track ID that plays this recording
    #[arg(long = "spotify-track")]
    spotify_track: Vec<String>,
    /// a work the recording sings: title=...,kind=original|cover|variant|medley|mashup,start=s,end=s,iswc=...,mbid=...
    #[arg(long)]
    work: Vec<String>,
    /// the venue's LRC, TTML or text file
    #[arg(long)]
    lyrics: Option<PathBuf>,
    /// Velvet Display's Lyrics folder, to find the venue's file by name
    #[arg(long)]
    lyrics_folder: Option<PathBuf>,
    /// defaults to MUSIXMATCH_API_KEY; words from Musixmatch are never kept
    #[arg(long, env = "MUSIXMATCH_API_KEY", hide_env_values = true)]
    musixmatch_key: Option<String>,
    /// don't ask AudienceKit (through Velvet Display) for words this Mac has no source for
    #[arg(long)]
    no_audiencekit: bool,
    /// a local MusicBrainz mirror (postgres), for the recording's works
    #[arg(long)]
    musicbrainz_dsn: Option<String>,
    /// MusicBrainz's web service, or a local mirror's (default musicbrainz.org, at most one request a second)
    #[arg(long)]
    musicbrainz_server: Option<String>,
    /// don't ask MusicBrainz for the recording's ID (it lets Velvet Display share the timing of a song with no
    /// Spotify track)
    #[arg(long)]
    no_musicbrainz: bool,
    /// Velvet Display's Timing folder
    #[arg(long)]
    out: Option<PathBuf>,
    /// the models folder (default VELVET_ALIGN_MODELS_DIR, else ~/Library/Application Support/velvet-align/models)
    #[arg(long)]
    models: Option<PathBuf>,
    /// CMUdict's dictionary file, for syllable counts (default VELVET_ALIGN_CMUDICT); without it, a rule of thumb
    #[arg(long)]
    cmudict: Option<PathBuf>,
    /// auto, cpu or coreml. auto runs on the CPU; coreml tries Core ML for wav2vec2 on a Mac (Demucs stays on the CPU)
    #[arg(long, default_value = "auto")]
    device: String,
    /// align against the whole mix, without Demucs
    #[arg(long)]
    no_separate: bool,
    /// re-run even when this timing is cached
    #[arg(long)]
    force: bool,
    /// experimental: estimate each syllable's pitch transposed to Key of C (from vocal stem)
    #[arg(long)]
    melody: bool,
    /// Extract native audio features and align lyrics with melody, in one resumable run
    #[arg(long, conflicts_with = "features_only")]
    all: bool,
    /// Also extract tempo, beat grid, onsets, loudness, spectral descriptors and vocal pitch/range
    #[arg(long)]
    features: bool,
    /// Extract audio features without looking up or aligning lyrics
    #[arg(long, conflicts_with = "melody")]
    features_only: bool,
    /// Skip learned sound embeddings; extract only native DSP measurements
    #[arg(long)]
    no_embeddings: bool,
    /// Embedding backends to run independently; all enables the research comparison set
    #[arg(long, value_delimiter = ',', value_parser = ["clap2", "beats", "musicfm", "clap", "all"], default_value = "beats")]
    sound_models: Vec<String>,
}

impl Args {
    fn options(&self) -> Options {
        Options {
            lyrics_folder: self.lyrics_folder.clone(),
            musixmatch_key: self.musixmatch_key.clone(),
            no_audiencekit: self.no_audiencekit,
            musicbrainz_dsn: self.musicbrainz_dsn.clone(),
            musicbrainz_server: self.musicbrainz_server.clone(),
            no_musicbrainz: self.no_musicbrainz,
            out: self.out.clone(),
            device: self.device.clone(),
            no_separate: self.no_separate,
            force: self.force,
            models: self.models.clone(),
            dry_run: self.dry_run,
            melody: self.melody || self.all,
            features: self.features || self.all || self.features_only,
            features_only: self.features_only,
            no_embeddings: self.no_embeddings,
            sound_models: self.sound_models.clone(),
        }
    }

    /// The settings the background agent keeps: the folders and models it was installed with.
    fn agent_arguments(&self) -> Vec<String> {
        let mut out = vec![];
        let mut path = |flag: &str, value: &Option<PathBuf>| {
            if let Some(v) = value {
                let v = std::path::absolute(v).unwrap_or(v.clone());
                out.extend([flag.to_string(), v.to_string_lossy().into_owned()]);
            }
        };
        path("--out", &self.out);
        path("--models", &self.models);
        path("--cmudict", &self.cmudict);
        path("--lyrics-folder", &self.lyrics_folder);
        if self.no_separate {
            out.push("--no-separate".into());
        }
        if self.no_musicbrainz {
            out.push("--no-musicbrainz".into());
        }
        if self.melody || self.all {
            out.push("--melody".into());
        }
        if self.features || self.all {
            out.push("--features".into());
        }
        if self.features_only {
            out.push("--features-only".into());
        }
        if self.no_embeddings {
            out.push("--no-embeddings".into());
        }
        out.extend(["--sound-models".into(), self.sound_models.join(",")]);
        out
    }

    fn song_details_given(&self) -> bool {
        self.title.is_some()
            || self.artist.is_some()
            || self.album.is_some()
            || self.isrc.is_some()
            || self.mbid.is_some()
            || !self.spotify_track.is_empty()
            || !self.work.is_empty()
            || self.lyrics.is_some()
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    text::load_cmudict(args.cmudict.as_deref());
    ExitCode::from(match run_cli(&args) {
        Ok(code) => code as u8,
        Err(error) => {
            eprintln!("{error}");
            2
        }
    })
}

/// Recompute from line flags so earlier version 1 files can be reviewed too.
fn quality_report(folder: &std::path::Path) -> Result<serde_json::Value, String> {
    use velvet_align::timing::{FORMAT, quality_fields};
    let mut rows = Vec::new();
    for entry in std::fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if !path.extension().is_some_and(|s| s == "json") || !path.is_file() {
            continue;
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let doc: serde_json::Value = match serde_json::from_slice(&bytes) {
            Ok(doc) => doc,
            Err(error) => {
                eprintln!("{}: {error}", path.display());
                continue;
            }
        };
        if doc["format"] != FORMAT {
            continue;
        }
        let fields =
            doc["lines"].as_array().ok_or_else(|| "missing lines".to_string()).and_then(|lines| quality_fields(lines));
        let mut row = match fields {
            Ok(fields) => serde_json::Value::Object(fields),
            Err(error) => {
                eprintln!("{}: {error}", path.display());
                continue;
            }
        };
        row["title"] = doc["recording"]["title"].clone();
        row["artist"] = doc["recording"]["artist"].clone();
        row["file"] = serde_json::json!(path);
        rows.push(row);
    }
    let score = |r: &serde_json::Value| r["qualityScore"].as_f64().unwrap_or(f64::INFINITY);
    rows.sort_by(|a, b| score(a).total_cmp(&score(b)).then_with(|| a["file"].as_str().cmp(&b["file"].as_str())));
    Ok(serde_json::Value::Array(rows))
}

fn run_cli(args: &Args) -> Result<i32, String> {
    if let Some(folder) = &args.quality {
        println!("{}", velvet_align::timing::to_json_text(&quality_report(folder)?));
        return Ok(0);
    }
    if let Some(path) = &args.fingerprint {
        let mut request = serde_json::Map::new();
        request.insert("audio".into(), path.to_string_lossy().into_owned().into());
        request.insert("seconds".into(), args.length.into());
        let answer = velvet_align::ffi::fingerprint(&request);
        if let Some(error) = answer.get("error").and_then(serde_json::Value::as_str) {
            return Err(error.to_string());
        }
        println!("{answer}");
        return Ok(0);
    }
    if args.uninstall_agent {
        agent::uninstall();
        println!("Stopped and removed the background aligner.");
        return Ok(0);
    }
    if args.install_agent {
        let path = agent::install(&args.agent_arguments())?;
        println!(
            "The background aligner runs now and at every login ({}). Velvet Display's Time These Songs button \
                  hands it folders; its log is ~/Library/Logs/velvet-align.log.",
            path.display()
        );
        return Ok(0);
    }
    let options = args.options();
    if args.watch {
        let mut session = Session::new(options.clone());
        let mut aligner = velvet_align::default_aligner(options.models.as_deref(), &options.device);
        let force = options.force;
        let mut run_folder = |folder: &std::path::Path,
                              playlist: Option<&std::path::Path>,
                              job_force: bool,
                              progress: Option<run::Progress>| {
            session.options.force = force || job_force;
            run::run_batch(&mut session, &mut *aligner, folder, playlist, None, progress)
        };
        agent::watch(&run::default_folder("Timing Jobs"), &options.out(), &mut run_folder, Duration::from_secs(10));
    }
    if let Some(folder) = &args.folder {
        if args.song_details_given() {
            return Err(
                "--title, --artist, --album, --isrc, --mbid, --spotify-track, --work and --lyrics are for one \
                        --audio file; a folder's songs come from their tags, file names or the playlist."
                    .into(),
            );
        }
        let mut session = Session::new(options.clone());
        let mut aligner = velvet_align::default_aligner(options.models.as_deref(), &options.device);
        return run::run_batch(
            &mut session,
            &mut *aligner,
            folder,
            args.playlist.as_deref(),
            args.missing.as_deref(),
            None,
        );
    }
    if args.playlist.is_some() || args.missing.is_some() || args.dry_run {
        return Err("--playlist, --missing and --dry-run go with --folder.".into());
    }
    let audio = args.audio.clone().unwrap_or_default();
    if !audio.is_file() {
        return Err(format!("No audio file at {}", audio.display()));
    }
    let song = Song {
        audio,
        title: args.title.clone(),
        artist: args.artist.clone(),
        album: args.album.clone(),
        isrc: args.isrc.clone(),
        mbid: args.mbid.clone(),
        spotify_track_ids: args.spotify_track.clone(),
        works: args.work.clone(),
        lyrics: args.lyrics.clone(),
        words: None,
    };
    let separate = !options.no_separate;
    let model = run::model_name_with_melody(separate, options.melody);
    let out = options.out();
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut session = Session::new(options.clone());
    let mut aligner = velvet_align::default_aligner(options.models.as_deref(), &options.device);
    let feature_result = if options.features {
        velvet_align::features::extract(&song, &options, &mut *aligner, None).map(|_| ())
    } else {
        Ok(())
    };
    if options.features_only {
        feature_result?;
        return Ok(0);
    }
    if let Err(error) = &feature_result {
        eprintln!("Audio features failed: {error}");
    }
    let timing_result = (|| match session.prepare(&song, &model, &out, None)? {
        Prepared::Outcome(run::REQUESTED) => {
            eprintln!(
                "Asked AudienceKit for the words through Velvet Display (it must be running and signed in): run \
                       this again in a minute."
            );
            Ok(3)
        }
        Prepared::Outcome(run::NO_LYRICS) => {
            eprintln!(
                "No lyrics: give --lyrics, put the venue's file in the Lyrics folder, or set MUSIXMATCH_API_KEY."
            );
            Ok(3)
        }
        Prepared::Outcome(_) => {
            println!("Already timed in {}", out.display());
            Ok(0)
        }
        Prepared::Job(job) => {
            let (lines, pitch, melody_key) =
                aligner.align_with_melody(&job, job.separate.unwrap_or(separate), options.melody)?;
            println!("{}", run::write_with_extras(&job, &lines, pitch.as_ref(), melody_key.as_ref(), &model)?);
            Ok(0)
        }
    })();
    if feature_result.is_err() { Ok(1) } else { timing_result }
}
