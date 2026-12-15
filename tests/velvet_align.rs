//! velvet-align without the models: the CTC aligner on made-up probabilities, the timing file's shape, the lyric
//! sources, a night's set through a fake aligner, the words proxy, redo requests and the background agent. Ported
//! from the Python tool's tests (archive/python/tests); the words are placeholders.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};
use velvet_align::align::{self, OVERRUN_SECONDS};
use velvet_align::ctc::LogProbs;
use velvet_align::lyrics::{self, Lyrics};
use velvet_align::proxy::{self, Cached, Proxy};
use velvet_align::run::{self, Aligner, Job, Options, Session};
use velvet_align::timing::{self, CharTime, Line, Recording, WorkLink};
use velvet_align::{agent, batch, identity, redo, text};

const VOCABULARY: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'";

/// Log probabilities that spell `sequence` (letters, "|" for spaces) with blanks between, and the token lookup.
fn fake_model(sequence: &str) -> (LogProbs, impl Fn(char) -> Option<usize>) {
    let size = 2 + VOCABULARY.len();
    let index = |c: char| if c == '|' { 1 } else { 2 + VOCABULARY.find(c).unwrap() };
    let mut frames = vec![];
    for c in sequence.chars() {
        frames.extend([index(c); 3]);
        frames.push(0);
    }
    let total = frames.len() + 10;
    let mut probs = vec![vec![0.01f64; size]; total];
    for (i, token) in frames.iter().enumerate() {
        probs[i + 5][*token] = 0.95;
    }
    for row in probs.iter_mut().take(5) {
        row[0] = 0.95;
    }
    for row in probs.iter_mut().skip(frames.len() + 5) {
        row[0] = 0.95;
    }
    let values = probs
        .iter()
        .flat_map(|row| {
            let sum: f64 = row.iter().sum();
            row.iter().map(move |p| (p / sum).ln() as f32).collect::<Vec<_>>()
        })
        .collect();
    let token = |c: char| -> Option<usize> {
        if c == ' ' {
            return Some(1);
        }
        let upper = c.to_uppercase().next()?;
        VOCABULARY.find(upper).map(|i| i + 2)
    };
    (LogProbs::new(total, size, values), token)
}

#[test]
fn lines_align_with_and_without_line_timing() {
    let (log_probs, token) = fake_model("HI|YOU|BYE");
    let whole = align::align_lines(&["Hi you!", "Bye"], &[None, None], &log_probs, &token, 0, 0.02);
    assert_eq!(whole[0].iter().map(|c| c.index).collect::<Vec<_>>(), [0, 1, 3, 4, 5]);
    assert_eq!(whole[1].iter().map(|c| c.index).collect::<Vec<_>>(), [0, 1, 2]);
    assert!((whole[0][0].start - 5.0 * 0.02).abs() < 1e-9);
    let windowed = align::align_lines(&["Hi you!", "Bye"], &[Some(0.0), Some(0.4)], &log_probs, &token, 0, 0.02);
    assert_eq!(windowed[1].iter().map(|c| c.index).collect::<Vec<_>>(), [0, 1, 2]);
}

#[test]
fn a_lines_last_word_stays_out_of_the_next_line() {
    // "ME" is sung only at the very end, in the next line's time: with line timing, the first line may not reach it.
    let (log_probs, token) = fake_model("ME|HI|ME");
    let lines = align::align_lines(&["Me hi", "Me"], &[Some(0.0), Some(0.25)], &log_probs, &token, 0, 0.02);
    assert!(lines[0].last().unwrap().end <= 0.25 + OVERRUN_SECONDS + 0.0001);
    assert!(lines[1][0].start >= lines[0].last().unwrap().end);
}

fn hello_chars(score: f64) -> Vec<CharTime> {
    (0..11)
        .map(|i| CharTime { index: i, start: 1.0 + i as f64 * 0.1, end: 1.0 + i as f64 * 0.1 + 0.08, score })
        .collect()
}

fn three(_: &str) -> Vec<String> {
    vec!["Hel".into(), "lo ".into(), "world".into()]
}

#[test]
fn timing_lines_hold_no_words_and_flag_mismatches() {
    let line = timing::syllable_line("Hello world", &hello_chars(0.9), Some(1.0), Some(3.0), Some(&three));
    assert_eq!(line.digest, text::digest("Hello world"));
    assert_eq!(line.syllables.iter().map(|s| s.length).collect::<Vec<_>>(), [3, 3, 5]);
    assert_eq!(line.syllables.iter().map(|s| s.start).collect::<Vec<_>>(), [1.0, 1.3, 1.6]);
    assert_eq!(line.syllables[0].end, 1.3);
    assert!((line.syllables[2].end - 2.08).abs() < 1e-9);
    assert_eq!(line.flag, None);
    let weak = timing::syllable_line("Hello world", &hello_chars(0.1), Some(1.0), Some(3.0), None);
    assert_eq!(weak.flag.as_deref(), Some("mismatch"));
    let late = timing::syllable_line("Hello world", &hello_chars(0.9), Some(5.0), Some(8.0), None);
    assert_eq!(late.flag.as_deref(), Some("drift"));
    // Nothing aligned: spread over the line's time.
    let spread = timing::syllable_line("Hello world", &[], Some(10.0), Some(12.0), Some(&three));
    assert_eq!(spread.syllables[0].start, 10.0);
    assert!((spread.syllables[2].end - 12.0).abs() < 1e-9);
    assert_eq!(spread.flag.as_deref(), Some("mismatch"));
    let instrumental = timing::syllable_line("", &[], Some(20.0), Some(30.0), None);
    assert_eq!(
        serde_json::to_value(&instrumental).unwrap(),
        json!({"digest": "", "start": 20.0, "end": 30.0, "syllables": []})
    );
}

#[test]
fn the_document_and_its_cache_file_match_staffkit() {
    let recording = Recording {
        title: "Hello".into(),
        artist: Some("Someone".into()),
        isrc: Some("us-abc-26-00001".into()),
        spotify_track_ids: vec!["abc".into()],
        ..Default::default()
    };
    assert_eq!(recording.key(), "isrc:USABC2600001");
    let loose = |t: &str, a: &str, b: &str| Recording {
        title: t.into(),
        artist: Some(a.into()),
        album: Some(b.into()),
        ..Default::default()
    };
    assert_eq!(loose("song!", "ARTIST", "album").key(), loose("Song", "Artist", "Album").key());
    let works = [
        WorkLink::parse("title=A,kind=medley,start=0,end=105").unwrap(),
        WorkLink::parse("title=B,kind=medley,start=110").unwrap(),
    ];
    let doc = timing::document(&recording, &works, &["Hello world"], &[], "test/1");
    assert_eq!(doc["format"], "velvet-syllables/1");
    assert_eq!(
        doc["recording"],
        json!({"title": "Hello", "artist": "Someone", "isrc": "us-abc-26-00001", "spotifyTrackIds": ["abc"]})
    );
    assert_eq!(doc["works"][0], json!({"work": {"title": "A"}, "kind": "medley", "start": 0.0, "end": 105.0}));
    assert_eq!(doc["works"][1], json!({"work": {"title": "B"}, "kind": "medley", "start": 110.0}));
    // Computed with the Python tool.
    assert_eq!(doc["lyricVersion"], "bd9f9a630389c924");
    let name = timing::file_name(&recording, &["Hello world"], "test/1");
    assert!(name.len() == 29 && name.ends_with(".json"));
    assert!(WorkLink::parse("title=A,kind=karaoke").is_err());
}

#[test]
fn the_timing_file_is_written_as_python_wrote_it() {
    let value = json!({"a": [1, {"b": "é"}], "c": {}});
    assert_eq!(timing::to_json_text(&value), "{\n \"a\": [\n  1,\n  {\n   \"b\": \"é\"\n  }\n ],\n \"c\": {}\n}");
}

#[test]
fn ttml_has_the_words_only_for_matching_lines() {
    let line = timing::syllable_line("Hello world", &hello_chars(0.9), Some(1.0), Some(3.0), Some(&three));
    let ttml = timing::ttml(&["Hello world"], std::slice::from_ref(&line), Some("Hello"), Some("Someone & co"));
    assert!(ttml.contains(r#"<span begin="00:00:01.000" end="00:00:01.300">Hel</span>"#));
    assert!(ttml.contains(">lo</span> <span"));
    assert!(ttml.contains("Someone &amp; co"));
    assert!(!timing::ttml(&["Other words"], &[line], None, None).contains("<p "));
}

#[test]
fn lyric_sources() {
    let lrc =
        "[ar:Someone]\n[ti:A Song]\n[offset:+500]\n[00:12.50]First line\n[00:20.00][01:05.25]Chorus line\n[00:30:10]\n";
    assert_eq!(
        lyrics::parse_lrc(lrc),
        [
            (12.0, "First line".to_string()),
            (19.5, "Chorus line".into()),
            (29.6, String::new()),
            (64.75, "Chorus line".into())
        ]
    );
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("Lyrics");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("Some Singer - Placeholder Song.lrc"), "[00:01.00]First placeholder line\n").unwrap();
    let found = lyrics::from_folder(&folder, Some("Placeholder song"), Some("some singer"), &[]).unwrap();
    assert!(found.venue_owned);
    assert_eq!(found.times, [Some(1.0)]);
    std::fs::write(folder.join("4uLU6hMCjMI75M1A2tKUQC.ttml"),
                   r#"<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p begin="00:02.500">Second <span>line</span></p></div></body></tt>"#)
        .unwrap();
    let by_id = lyrics::from_folder(&folder, Some("Other"), None, &["4uLU6hMCjMI75M1A2tKUQC".into()]).unwrap();
    assert_eq!(by_id.lines, ["Second line"]);
    assert_eq!(by_id.times, [Some(2.5)]);
    assert!(lyrics::from_folder(&folder, Some("Missing"), None, &[]).is_none());
    assert!(lyrics::from_musixmatch("Song", None, None, Some("")).is_none());
}

#[test]
fn musicbrainz_rows_become_work_links() {
    let row = |gid: &str, name: &str, iswc: Option<&str>, attribute: Option<&str>| {
        (gid.to_string(), name.to_string(), iswc.map(String::from), attribute.map(String::from))
    };
    let rows = [
        row("w1", "Bring Him Home", None, Some("medley")),
        row("w1", "Bring Him Home", Some("T-1"), None),
        row("w2", "Empty Chairs", None, Some("medley")),
        row("w3", "Hallelujah", Some("T-3"), Some("cover")),
        row("w4", "Live One", None, Some("live")),
        row("w5", "Plain", None, None),
    ];
    let links = identity::works_from_rows(&rows);
    let got: Vec<(&str, &str, Option<&str>)> =
        links.iter().map(|l| (l.title.as_str(), l.kind.as_str(), l.iswc.as_deref())).collect();
    assert_eq!(
        got,
        [
            ("Bring Him Home", "medley", Some("T-1")),
            ("Empty Chairs", "medley", None),
            ("Hallelujah", "cover", Some("T-3")),
            ("Live One", "variant", None),
            ("Plain", "original", None)
        ]
    );
}

#[test]
fn fingerprint_similarity_survives_a_shift_and_a_few_bits() {
    // A small xorshift, for repeatable "random" sub-fingerprints.
    let mut state = 7u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u32
    };
    let a: Vec<u32> = (0..200).map(|_| next()).collect();
    let mut b = a[5..].to_vec();
    b[10] ^= 0b111;
    assert!(identity::similarity(&a, &b, 10) > 0.99);
    let other: Vec<u32> = (0..200).map(|_| next()).collect();
    assert!(identity::similarity(&a, &other, 10) < 0.6);
}

#[test]
fn a_playlist_finds_its_songs_in_a_folder() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("Set");
    std::fs::create_dir_all(folder.join("disc 2")).unwrap();
    for name in [
        "01 - Idina Menzel - Defying Gravity.m4a",
        "disc 2/Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac",
        "Kristin Chenoweth - Popular (Remastered 2011).mp3",
        ".hidden.m4a",
        "cover.jpg",
    ] {
        std::fs::write(folder.join(name), b"").unwrap();
    }
    let files = batch::audio_files(&folder);
    let names: Vec<String> = files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(
        names,
        [
            "01 - Idina Menzel - Defying Gravity.m4a",
            "Kristin Chenoweth - Popular (Remastered 2011).mp3",
            "Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac"
        ]
    );

    let playlist = dir.path().join("night.csv");
    std::fs::write(
        &playlist,
        "Track URI,Track Name,Artist Name(s),ISRC\n\
        spotify:track:0aaaaaaaaaaaaaaaaaaaaa,Defying Gravity,\"Idina Menzel, Kristin Chenoweth\",\n\
        spotify:track:4uLU6hMCjMI75M1A2tKUQC,Bring Him Home,Colm Wilkinson,\n\
        spotify:track:1bbbbbbbbbbbbbbbbbbbbb,Popular,Kristin Chenoweth,\n\
        spotify:track:0aaaaaaaaaaaaaaaaaaaaa,Defying Gravity,Idina Menzel,\n\
        spotify:track:2ccccccccccccccccccccc,On My Own,Lea Salonga,USUM70000001\n",
    )
    .unwrap();
    let tracks = batch::read_playlist(&playlist).unwrap();
    assert_eq!(
        tracks[0],
        batch::Track {
            title: Some("Defying Gravity".into()),
            artist: Some("Idina Menzel".into()),
            spotify_track_id: Some("0aaaaaaaaaaaaaaaaaaaaa".into()),
            isrc: None,
        }
    );
    let (songs, missing) = batch::match_tracks(&tracks, &files);
    // The playlist's order and names; Defying Gravity once though it's listed twice; the Spotify ID in a file name
    // matches whatever the file is called.
    let got: Vec<(String, Option<String>, Vec<String>)> = songs
        .iter()
        .map(|s| {
            (s.audio.file_name().unwrap().to_string_lossy().into_owned(), s.title.clone(), s.spotify_track_ids.clone())
        })
        .collect();
    assert_eq!(
        got,
        [
            (
                "01 - Idina Menzel - Defying Gravity.m4a".into(),
                Some("Defying Gravity".into()),
                vec!["0aaaaaaaaaaaaaaaaaaaaa".into()]
            ),
            (
                "Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac".into(),
                Some("Bring Him Home".into()),
                vec!["4uLU6hMCjMI75M1A2tKUQC".into()]
            ),
            (
                "Kristin Chenoweth - Popular (Remastered 2011).mp3".into(),
                Some("Popular".into()),
                vec!["1bbbbbbbbbbbbbbbbbbbbb".into()]
            ),
        ]
    );
    assert_eq!(missing.iter().map(|t| t.title.clone().unwrap()).collect::<Vec<_>>(), ["On My Own"]);
    let out = dir.path().join("missing.csv");
    batch::write_missing(&out, &missing).unwrap();
    assert_eq!(
        std::fs::read_to_string(&out).unwrap().lines().nth(1).unwrap(),
        "2ccccccccccccccccccccc,On My Own,Lea Salonga,USUM70000001"
    );
}

#[test]
fn playlists_read_json_and_links() {
    let dir = tempfile::tempdir().unwrap();
    let listed = dir.path().join("list.json");
    std::fs::write(&listed, json!({"entries": [
        {"mediaItem": {"title": "Popular", "artist": "Kristin Chenoweth", "spotifyTrackId": "1bbbbbbbbbbbbbbbbbbbbb"}},
        {"track": {"name": "Bring Him Home", "artists": [{"name": "Colm Wilkinson"}], "id": "4uLU6hMCjMI75M1A2tKUQC",
                   "external_ids": {"isrc": "GBAYE8700001"}}},
    ]}).to_string()).unwrap();
    let track = |t: &str, a: &str, id: &str, isrc: Option<&str>| batch::Track {
        title: Some(t.into()),
        artist: Some(a.into()),
        spotify_track_id: Some(id.into()),
        isrc: isrc.map(String::from),
    };
    assert_eq!(
        batch::read_playlist(&listed).unwrap(),
        [
            track("Popular", "Kristin Chenoweth", "1bbbbbbbbbbbbbbbbbbbbb", None),
            track("Bring Him Home", "Colm Wilkinson", "4uLU6hMCjMI75M1A2tKUQC", Some("GBAYE8700001")),
        ]
    );
    let links = dir.path().join("links.txt");
    std::fs::write(&links, "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=abc\nnot a track\n").unwrap();
    assert_eq!(
        batch::read_playlist(&links).unwrap(),
        [batch::Track { spotify_track_id: Some("4uLU6hMCjMI75M1A2tKUQC".into()), ..Default::default() }]
    );
}

/// A fake aligner: each line spread over its own time, and the songs and separations it was asked for.
#[derive(Default)]
struct Fake {
    titles: Vec<String>,
    separations: Vec<Option<bool>>,
}

impl Aligner for Fake {
    fn lines(&mut self, job: &Job, _separate: bool) -> Result<Vec<Line>, String> {
        self.titles.push(job.recording.title.clone());
        self.separations.push(job.separate);
        Ok(job
            .words
            .lines
            .iter()
            .zip(&job.words.times)
            .map(|(line, time)| timing::syllable_line(line, &[], *time, None, None))
            .collect())
    }
}

struct Venue {
    _dir: tempfile::TempDir,
    root: PathBuf,
    folder: PathBuf,
    lyrics: PathBuf,
    out: PathBuf,
}

impl Venue {
    fn new() -> Venue {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let (folder, lyrics, out) = (root.join("Set"), root.join("Lyrics"), root.join("Timing"));
        for path in [&folder, &lyrics, &out] {
            std::fs::create_dir_all(path).unwrap();
        }
        Venue { _dir: dir, root, folder, lyrics, out }
    }

    fn session(&self, audiencekit: bool, dry_run: bool) -> Session {
        let mut session = Session::new(Options {
            lyrics_folder: Some(self.lyrics.clone()),
            no_audiencekit: !audiencekit,
            no_musicbrainz: true,
            out: Some(self.out.clone()),
            device: "cpu".into(),
            dry_run,
            ..Default::default()
        });
        session.proxy = Proxy::new(self.root.join("Lyrics Requests"), self.root.join("Lyrics Cache"));
        session.proxy.wait_hook = Some(|_, _| {});
        session
    }

    /// Runs the folder; the outcomes counted.
    fn run(&self, session: &mut Session, aligner: &mut dyn Aligner) -> BTreeMap<String, Vec<String>> {
        let mut outcomes: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut progress = |_: usize, _: usize, song: &str, outcome: Option<&str>| {
            if let Some(outcome) = outcome {
                outcomes.entry(outcome.into()).or_default().push(song.into());
            }
        };
        let code = run::run_batch(session, aligner, &self.folder, None, None, Some(&mut progress)).unwrap();
        assert_eq!(code, 0);
        outcomes
    }

    fn files(&self, suffix: &str) -> Vec<PathBuf> {
        let mut found: Vec<PathBuf> = std::fs::read_dir(&self.out)
            .unwrap()
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| p.extension().is_some_and(|e| e == suffix) && p.file_name().unwrap() != ".velvet-align.json")
            .collect();
        found.sort();
        found
    }
}

fn write(path: &Path, content: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, content).unwrap();
}

#[test]
fn batch_skips_timed_songs_and_lists_the_rest() {
    let venue = Venue::new();
    for name in ["Some Singer - Placeholder Song.m4a", "Nobody - Wordless.m4a", "Other Singer - Second Song.m4a"] {
        write(&venue.folder.join(name), "");
    }
    write(&venue.lyrics.join("Some Singer - Placeholder Song.lrc"), "[00:12.50]First placeholder line\n");
    write(&venue.lyrics.join("Second Song.txt"), "Second placeholder line\n");
    // Second Song is already timed with these words and this model.
    let recording =
        Recording { title: "Second Song".into(), artist: Some("Other Singer".into()), ..Default::default() };
    write(&venue.out.join(timing::file_name(&recording, &["Second placeholder line"], &run::model_name(true))), "{}");

    let mut fake = Fake::default();
    let dry = venue.run(&mut venue.session(false, true), &mut fake);
    assert!(fake.titles.is_empty());
    assert_eq!(dry["to time"], ["Some Singer - Placeholder Song"]);

    let mut session = venue.session(false, false);
    let outcomes = venue.run(&mut session, &mut fake);
    assert_eq!(fake.titles, ["Placeholder Song"]);
    assert_eq!(
        outcomes.iter().map(|(k, v)| (k.as_str(), v.len())).collect::<Vec<_>>(),
        [("already timed", 1), ("no lyrics", 1), ("timed", 1)]
    );
    assert_eq!(outcomes["no lyrics"], ["Nobody - Wordless"]);
    assert_eq!(venue.files("json").len(), 2);
    // A venue's LRC is its own words, so the TTML copy is kept beside the timing.
    assert_eq!(venue.files("ttml").len(), 1);

    venue.run(&mut session, &mut fake);
    assert_eq!(fake.titles, ["Placeholder Song"]);
}

#[test]
fn words_come_through_velvet_display_when_nothing_else_has_them() {
    let venue = Venue::new();
    write(&venue.folder.join("Some Singer - Placeholder Song.m4a"), "");
    write(&venue.folder.join("Nobody - Wordless.m4a"), "");
    let mut fake = Fake::default();
    let dry = venue.run(&mut venue.session(true, true), &mut fake);
    assert_eq!(dry["words asked for"].len(), 2);
    let requests = venue.root.join("Lyrics Requests");
    assert_eq!(std::fs::read_dir(&requests).unwrap().count(), 2);

    // Velvet Display answers while velvet-align waits: synced words for one song, none for the other.
    let mut session = venue.session(true, false);
    session.proxy.wait_hook = Some(|proxy: &Proxy, _: Duration| {
        std::fs::create_dir_all(&proxy.cache).unwrap();
        for entry in std::fs::read_dir(&proxy.requests).unwrap() {
            let path = entry.unwrap().path();
            let song: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            if song["title"] == "Placeholder Song" {
                assert_eq!(song["artist"], "Some Singer");
                std::fs::write(proxy.cache.join(format!("{stem}.lrc")), "[00:12.50]First placeholder line\n").unwrap();
            } else {
                std::fs::write(proxy.cache.join(format!("{stem}.none")), "").unwrap();
            }
            std::fs::remove_file(path).unwrap();
        }
    });
    let outcomes = venue.run(&mut session, &mut fake);
    assert_eq!(outcomes["timed"].len(), 1);
    assert_eq!(outcomes["no lyrics"], ["Nobody - Wordless"]);
    let timed: Value = serde_json::from_str(&std::fs::read_to_string(&venue.files("json")[0]).unwrap()).unwrap();
    assert_eq!(timed["lines"][0]["start"], 12.5);
    let cached = std::fs::read_dir(&session.proxy.cache)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|s| s == "lrc"))
        .unwrap();
    write(&cached, "[00:14.00]First placeholder line\n");
    assert_eq!(venue.run(&mut session, &mut fake)["timed"].len(), 1);
    let updated: Value = serde_json::from_slice(&std::fs::read(&venue.files("json")[0]).unwrap()).unwrap();
    assert_eq!(updated["lines"][0]["start"], 14.0);
    assert_eq!(std::fs::read_dir(&requests).unwrap().count(), 0);
}

#[test]
fn a_cached_answer_is_used_without_asking_again() {
    let dir = tempfile::tempdir().unwrap();
    let recording =
        Recording { title: "Second Song".into(), artist: Some("Other Singer".into()), ..Default::default() };
    let asker = Proxy::new(dir.path().join("Requests"), dir.path().join("Cache"));
    assert!(asker.cached(&recording).is_none());
    assert!(asker.request(&recording));
    assert_eq!(asker.pending(), 1);
    write(
        &dir.path().join("Cache").join(format!("{}.txt", proxy::key(&recording))),
        "First placeholder line\nSecond placeholder line\n",
    );
    let Some(Cached::Words(words)) = asker.cached(&recording) else { panic!("no words") };
    assert_eq!(words.lines, ["First placeholder line", "Second placeholder line"]);
    assert_eq!(words.source, "audiencekit");
}

#[test]
fn a_song_marked_as_badly_timed_is_timed_again_the_other_way() {
    let venue = Venue::new();
    write(&venue.folder.join("Some Singer - Placeholder Song.m4a"), "");
    write(&venue.lyrics.join("Some Singer - Placeholder Song.lrc"), "[00:12.50]First placeholder line\n");
    let mut fake = Fake::default();
    let mut session = venue.session(false, false);
    venue.run(&mut session, &mut fake);
    assert_eq!(fake.separations, [None]);
    let [timed] = venue.files("json").try_into().unwrap();

    // Velvet Display's Bad Timing: the timing moves to Rejected and a request names the model that made it.
    let rejected = venue.out.join("Rejected").join(timed.file_name().unwrap());
    write(&rejected, "");
    std::fs::rename(&timed, &rejected).unwrap();
    let _ = std::fs::remove_file(timed.with_extension("ttml"));
    let request = venue.out.join("Redo").join("placeholder.json");
    write(
        &request,
        &json!({"recording": {"title": "Placeholder Song", "artist": "Some Singer"},
                            "model": run::model_name(true), "lines": false})
        .to_string(),
    );
    venue.run(&mut session, &mut fake);
    assert_eq!(fake.separations, [None, Some(false)]);
    assert!(!request.exists());
    let [again] = venue.files("json").try_into().unwrap();
    let document: Value = serde_json::from_str(&std::fs::read_to_string(again).unwrap()).unwrap();
    assert_eq!(document["model"], run::model_name(false));

    // Done: the next run leaves it alone.
    venue.run(&mut session, &mut fake);
    assert_eq!(fake.separations, [None, Some(false)]);
}

#[test]
fn redo_requests_match_by_any_id_and_flip_the_separation() {
    let dir = tempfile::tempdir().unwrap();
    write(
        &dir.path().join("Redo/a.json"),
        &json!({"recording": {"title": "X",
        "spotifyTrackIds": ["4cOdK2wGLETKBW3PvgPWqT"], "isrc": "GB-AHT-03-00412"}, "model": "velvet-align/1 wav2vec2"})
        .to_string(),
    );
    write(&dir.path().join("Redo/broken.json"), "{");
    let [request] = redo::requests(dir.path()).try_into().unwrap();
    let other = |f: &dyn Fn(&mut Recording)| {
        let mut r = Recording::titled("Other");
        f(&mut r);
        r
    };
    assert!(request.matches(&other(&|r| r.isrc = Some("GBAHT0300412".into()))));
    assert!(request.matches(&other(&|r| r.spotify_track_ids = vec!["4cOdK2wGLETKBW3PvgPWqT".into()])));
    assert!(!request.matches(&other(&|r| r.artist = Some("Someone".into()))));
    assert!(request.separate(false, "htdemucs"));
    assert!(redo::find(dir.path(), &Recording::titled("Y")).is_none());
}

#[test]
fn the_agent_times_velvet_displays_jobs_and_reports_progress() {
    let dir = tempfile::tempdir().unwrap();
    let (jobs, out, music) = (dir.path().join("Timing Jobs"), dir.path().join("Timing"), dir.path().join("Music"));
    for path in [&jobs, &out, &music] {
        std::fs::create_dir_all(path).unwrap();
    }
    write(&jobs.join("abc.json"), &json!({"id": "abc", "folder": music, "at": 1}).to_string());
    let read = |path: PathBuf| -> Value { serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap() };
    let mut seen: Vec<PathBuf> = vec![];
    let status_path = jobs.join("abc.status.json");
    let mut run_folder = |folder: &Path, _: Option<&Path>, _: bool, progress: Option<run::Progress>| {
        seen.push(folder.to_path_buf());
        let progress = progress.unwrap();
        progress(1, 2, "Some Singer - Placeholder Song", None);
        let status = read(status_path.clone());
        assert_eq!(
            (status["state"].as_str(), status["song"].as_str()),
            (Some("running"), Some("Some Singer - Placeholder Song"))
        );
        progress(1, 2, "Some Singer - Placeholder Song", Some("timed"));
        progress(2, 2, "Nobody - Wordless", Some("no lyrics"));
        Ok(0)
    };
    assert!(agent::tick(&jobs, &out, &mut run_folder).unwrap());
    let status = read(jobs.join("abc.status.json"));
    assert_eq!(status["state"], "done");
    assert_eq!(status["counts"], json!({"timed": 1, "no lyrics": 1}));
    assert_eq!(status["total"], 2);
    assert_eq!(read(jobs.join("agent.json"))["version"], velvet_align::VERSION);
    assert_eq!(agent::folders(&jobs), [music.to_string_lossy().into_owned()]);
    // Done jobs aren't run again, and with nothing to redo the agent rests.
    assert!(!agent::tick(&jobs, &out, &mut run_folder).unwrap());
    assert_eq!(seen, std::slice::from_ref(&music));

    // A song marked as badly timed sends the agent through the folders it knows again.
    let request = out.join("Redo/song.json");
    write(&request, r#"{"recording": {"title": "Placeholder Song"}, "model": "m"}"#);
    let mut again: Vec<PathBuf> = vec![];
    let mut redo_folder = |folder: &Path, _: Option<&Path>, _: bool, _: Option<run::Progress>| {
        again.push(folder.to_path_buf());
        std::fs::remove_file(&request).unwrap();
        Ok(0)
    };
    assert!(agent::tick(&jobs, &out, &mut redo_folder).unwrap());
    assert_eq!(again, [music]);
    assert_eq!(read(jobs.join("redo.status.json"))["state"], "done");
}

#[test]
fn the_summary_reads_as_before() {
    let mut results: HashMap<String, Vec<String>> = HashMap::new();
    results.insert("timed".into(), vec!["A".into()]);
    results.insert("no lyrics".into(), vec!["B".into()]);
    assert_eq!(batch::summary(&results, false), "Done: timed 1, no lyrics 1\n  no lyrics: B");
}

#[test]
fn words_handed_over_need_no_file() {
    let venue = Venue::new();
    let audio = venue.folder.join("Some Singer - Placeholder Song.m4a");
    write(&audio, "");
    let song = run::Song {
        audio,
        words: Some(Lyrics::timed(vec![(1.0, "First placeholder line".into())], true, "venue")),
        ..Default::default()
    };
    let mut session = venue.session(false, false);
    let model = run::model_name(true);
    let run::Prepared::Job(job) = session.prepare(&song, &model, &venue.out, None).unwrap() else { panic!("no job") };
    assert_eq!(job.recording.title, "Some Singer - Placeholder Song");
    let lines = Fake::default().lines(&job, true).unwrap();
    let message = run::write(&job, &lines, &model).unwrap();
    assert!(message.starts_with("Timed 1 lines, quality 0/100 (poor)"));
    let doc: Value = serde_json::from_slice(&std::fs::read(&job.target).unwrap()).unwrap();
    assert_eq!(doc["qualityScore"], 0.0);
    assert_eq!(doc["qualityTimeline"][0]["flagged"], json!([0]));
    assert_eq!(doc["mismatchLines"], 1);
}

#[test]
fn partial_timing_bounds_repeated_words_and_preserves_untimed_neighbors() {
    // The first HI is a decoy. Keep the prefix, the timed HI, and the untimed
    // line before the final anchor even when the prefix contains the same words.
    let (probs, token) = fake_model("GO|HI|AAAAAAAAAAAAAAA|HI|YES|BYE|END");
    let lines = ["Go", "Hi", "Yes", "Bye", "End"];
    let times = [None, Some(1.86), None, Some(2.42), None];
    let result = align::align_lines(&lines, &times, &probs, &token, 0, 0.02);
    assert_eq!(result.iter().map(Vec::len).collect::<Vec<_>>(), [2, 2, 3, 3, 3]);
    for (line, expected) in result.iter().zip([0.1, 1.86, 2.1, 2.42, 2.74]) {
        assert!((line[0].start - expected).abs() < 0.001, "{line:?}");
    }
    let invalid = [None, Some(1.86), Some(f64::NAN), Some(2.42), None];
    assert_eq!(align::align_lines(&lines, &invalid, &probs, &token, 0, 0.02), result);
}

#[test]
fn a_sweep_retimes_corrected_and_removed_anchors_without_changing_the_filename() {
    let venue = Venue::new();
    write(&venue.folder.join("Singer - Test.m4a"), "");
    let path = venue.lyrics.join("Test.ttml");
    let mut fake = Fake::default();
    let mut session = venue.session(false, false);
    let mut targets = vec![];
    for stamp in ["begin=\"1s\"", "begin=\"2s\"", ""] {
        write(&path, &format!("<tt><body><p {stamp}>One</p><p>Two</p></body></tt>"));
        assert_eq!(venue.run(&mut session, &mut fake)["timed"].len(), 1);
        assert_eq!(venue.run(&mut session, &mut fake)["already timed"].len(), 1);
        let files = venue.files("json");
        assert_eq!(files.len(), 1);
        targets.push(files[0].clone());
        let doc: Value = serde_json::from_slice(&std::fs::read(&files[0]).unwrap()).unwrap();
        assert!(doc["alignmentInput"].is_string());
        assert!(!doc.to_string().contains("One"));
    }
    assert_eq!(fake.titles.len(), 3);
    assert!(targets.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn partial_lrc_keeps_unstamped_words_and_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.lrc");
    write(&path, "[ti:Test]\nLead\n[00:02]First\nNext\n[00:05]Last\n[offset:500]\n");
    let words = lyrics::from_file(&path).unwrap();
    assert_eq!(words.lines, ["Lead", "First", "Next", "Last"]);
    assert_eq!(words.times, [None, Some(1.5), None, Some(4.5)]);
}

#[test]
fn display_points_preserve_text_and_release_and_skip_redundant_silence() {
    let body = vec!["á"; 241].join(" ");
    let timed = |body: &str, start, end| {
        let words = Lyrics::timed(vec![(start, body.into()), (end, String::new())], true, "test");
        run::timed_lines(&words, &[vec![], vec![]]).remove(0)
    };
    let line = timed(&body, 1., 25.1);
    assert_eq!(line.syllables.len(), 120);
    assert_eq!(line.syllables.iter().map(|s| s.length).sum::<usize>(), body.chars().count());
    assert_eq!((line.start, line.end), (1., 25.1));
    assert!(line.syllables.windows(2).all(|w| w[0].end == w[1].start));
    let tied = timed("a b c", 2., 2.);
    assert_eq!(tied.syllables.len(), 1);
    assert_eq!(tied.syllables[0].length, 5);
    let pitch = timing::Pitch { rate: 20., frames: vec![None, Some(60.), None, Some(61.), None, None] };
    let doc = timing::document_with_pitch(&Recording::default(), &[], &[body], &[line], Some(&pitch), "model");
    assert_eq!(doc["pitch"]["frames"], json!([null, 60.0, null, 61.0]));
    assert_eq!(doc["pitch"]["rate"], 20.);
}

#[test]
fn marginal_matches_and_failures_dont_get_full_credit() {
    let lines: Vec<_> = [0.36, 0.91, 0.1]
        .into_iter()
        .map(|s| timing::syllable_line("Hello world", &hello_chars(s), None, None, None))
        .collect();
    let q = timing::Quality::measure(&lines);
    assert_eq!(q.quality_score, Some(54.0));
    assert_eq!(q.flagged_lines, 1);
    assert_eq!(timing::Quality::measure(&lines[..1]).quality_score, Some(76.));
    assert_eq!(timing::Quality::measure(&lines[1..2]).quality_score, Some(86.));
    let doc = timing::document(&Recording::default(), &[], &["Hello world"; 3], &lines, "test");
    assert_eq!(doc["qualityScore"], 54.);
    assert_eq!(doc["qualityTimeline"][0]["score"], 54.);
}
