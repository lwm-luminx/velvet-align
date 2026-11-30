//! The MusicBrainz identity and a library sweep: asked once a file, and a song timed before MusicBrainz knew it keeps
//! its timing under its new identity. MusicBrainz answers from a table here, never over the network.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use velvet_align::musicbrainz::{self, Client};
use velvet_align::run::{self, Aligner, Job, Options, Session};
use velvet_align::timing::{self, Line, Recording};

const MBID: &str = "5b11f4ce-a62d-471e-81fc-a69a8278c7da";
const OTHER: &str = "11111111-2222-3333-4444-555555555555";
const WORK: &str = "0e7c5d2c-0000-4000-8000-000000000001";

fn recording_reply(mbid: &str) -> Value {
    json!({"id": mbid, "title": "Placeholder Song", "length": 230000,
           "artist-credit": [{"name": "Some Singer", "joinphrase": " & "}, {"name": "Other Singer"}],
           "isrcs": ["USDCA0300001"],
           "relations": [{"target-type": "work", "attributes": ["live"],
                          "work": {"id": WORK, "title": "Placeholder Song", "iswcs": ["T-070.137.584-4"]}}]})
}

/// MusicBrainz answering from a table of paths; the requests it got (path, full URL).
type Asked = Arc<Mutex<Vec<(String, String)>>>;

fn canned(replies: Vec<(String, Value)>) -> (Client, Asked) {
    let asked: Asked = Arc::default();
    let log = asked.clone();
    let replies: HashMap<String, Value> = replies.into_iter().collect();
    let client = Client::with_transport(
        None,
        Box::new(move |url: &str| {
            let path = url.trim_start_matches("https://musicbrainz.org/ws/2/").split('?').next().unwrap().to_string();
            log.lock().unwrap().push((path.clone(), url.to_string()));
            Ok(replies.get(&path).cloned())
        }),
    );
    (client, asked)
}

fn paths(asked: &Asked) -> Vec<String> {
    asked.lock().unwrap().iter().map(|(p, _)| p.clone()).collect()
}

#[test]
fn isrc_picks_the_recording_closest_in_length_and_its_works() {
    let (mut client, asked) = canned(vec![
        (
            "isrc/USDCA0300001".into(),
            json!({"recordings": [{"id": OTHER, "length": 400000}, {"id": MBID, "length": 231000}]}),
        ),
        (format!("recording/{MBID}"), recording_reply(MBID)),
    ]);
    let mut recording = Recording {
        title: "Placeholder Song".into(),
        isrc: Some("US-DCA-03-00001".into()),
        duration: Some(230.4),
        ..Default::default()
    };
    let (method, works) = musicbrainz::identify(&mut recording, &mut client).unwrap().unwrap();
    assert_eq!(method, "isrc");
    assert_eq!(recording.musicbrainz_recording_id.as_deref(), Some(MBID));
    assert_eq!(recording.artist.as_deref(), Some("Some Singer & Other Singer"));
    let got: Vec<_> = works
        .iter()
        .map(|w| (w.title.as_str(), w.kind.as_str(), w.iswc.as_deref(), w.musicbrainz_work_id.as_deref()))
        .collect();
    assert_eq!(got, [("Placeholder Song", "variant", Some("T-070.137.584-4"), Some(WORK))]);
    assert_eq!(paths(&asked), ["isrc/USDCA0300001".to_string(), format!("recording/{MBID}")]);
    assert_eq!(
        asked.lock().unwrap()[0].1,
        "https://musicbrainz.org/ws/2/isrc/USDCA0300001?inc=artist-credits&fmt=json"
    );
}

#[test]
fn search_needs_an_artist_a_good_score_and_a_close_length() {
    let (mut client, asked) = canned(vec![(
        "recording".into(),
        json!({"recordings": [
        {"id": OTHER, "score": 100, "length": 300000}, {"id": MBID, "score": 95, "length": 228000},
        {"id": WORK, "score": 60, "length": 230000}]}),
    )]);
    let mut no_artist = Recording { title: "Placeholder Song".into(), duration: Some(230.0), ..Default::default() };
    assert!(musicbrainz::identify(&mut no_artist, &mut client).unwrap().is_none());
    assert!(paths(&asked).is_empty());

    let mut recording = Recording {
        title: r#"Placeholder "Song""#.into(),
        artist: Some("Some Singer".into()),
        duration: Some(230.0),
        ..Default::default()
    };
    let (method, works) = musicbrainz::identify(&mut recording, &mut client).unwrap().unwrap();
    assert_eq!(
        (method.as_str(), works.len(), recording.musicbrainz_recording_id.as_deref()),
        ("search", 0, Some(MBID))
    );
    // The Lucene query, form encoded as Python's urlencode wrote it.
    assert!(
        asked.lock().unwrap()[0]
            .1
            .contains("query=recording%3A%22Placeholder+%5C%22Song%5C%22%22+AND+artist%3A%22Some+Singer%22")
    );

    let mut far = Recording {
        title: "Placeholder Song".into(),
        artist: Some("Some Singer".into()),
        duration: Some(120.0),
        ..Default::default()
    };
    assert!(musicbrainz::identify(&mut far, &mut client).unwrap().is_none());
}

#[test]
fn requests_name_the_tool_and_ask_for_json() {
    let client = Client::new(None);
    assert_eq!(
        client.url("isrc/USDCA0300001", &[("inc", "artist-credits")]),
        "https://musicbrainz.org/ws/2/isrc/USDCA0300001?inc=artist-credits&fmt=json"
    );
    assert!(musicbrainz::USER_AGENT.starts_with("velvet-align/"));
    assert!(musicbrainz::USER_AGENT.contains("( https://audiencekit.com )") && !musicbrainz::USER_AGENT.contains('@'));
    let mirror = Client::new(Some("http://mirror.local:5000/ws/2/"));
    assert!(mirror.url("isrc/X", &[]).starts_with("http://mirror.local:5000/ws/2/isrc/X?"));
}

#[test]
fn spotify_links_on_the_recording_join_its_track_ids() {
    let mut reply = recording_reply(MBID);
    reply["relations"].as_array_mut().unwrap().push(json!({"target-type": "url",
        "url": {"resource": "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"}}));
    let (mut client, _) = canned(vec![(format!("recording/{MBID}"), reply)]);
    let mut recording = Recording {
        title: "Placeholder Song".into(),
        musicbrainz_recording_id: Some(MBID.into()),
        ..Default::default()
    };
    musicbrainz::identify(&mut recording, &mut client).unwrap();
    assert_eq!(recording.spotify_track_ids, ["4uLU6hMCjMI75M1A2tKUQC"]);
}

struct Fake(Vec<String>);

impl Aligner for Fake {
    fn lines(&mut self, job: &Job, _separate: bool) -> Result<Vec<Line>, String> {
        self.0.push(job.recording.title.clone());
        Ok(vec![timing::syllable_line(&job.words.lines[0], &[], job.words.times[0], None, None)])
    }
}

fn write(path: &Path, content: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, content).unwrap();
}

fn documents(out: &Path) -> Vec<Value> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(out)
        .unwrap()
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| {
            p.extension().is_some_and(|e| e == "json") && !p.file_name().unwrap().to_string_lossy().starts_with('.')
        })
        .collect();
    found.sort();
    found.iter().map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()).collect()
}

fn sweep(folder: &Path, lyrics: &Path, out: &Path, client: Client, aligner: &mut Fake) -> HashMap<String, usize> {
    let mut session = Session::new(Options {
        lyrics_folder: Some(lyrics.into()),
        no_audiencekit: true,
        out: Some(out.into()),
        device: "cpu".into(),
        ..Default::default()
    });
    session.client = Some(client);
    let mut outcomes: HashMap<String, usize> = HashMap::new();
    let mut progress = |_: usize, _: usize, _: &str, outcome: Option<&str>| {
        if let Some(o) = outcome {
            *outcomes.entry(o.into()).or_default() += 1;
        }
    };
    assert_eq!(run::run_batch(&mut session, aligner, folder, None, None, Some(&mut progress)).unwrap(), 0);
    outcomes
}

#[test]
fn a_sweep_asks_once_relabels_old_timings_and_skips_what_it_knows() {
    let dir = tempfile::tempdir().unwrap();
    let (folder, lyrics, out) = (dir.path().join("Music"), dir.path().join("Lyrics"), dir.path().join("Timing"));
    write(&folder.join("Some Singer - Placeholder Song.m4a"), "a");
    write(&folder.join("Other Singer - Second Song.m4a"), "b");
    write(&folder.join("Nobody - Wordless.m4a"), "c");
    write(&lyrics.join("Some Singer - Placeholder Song.lrc"), "[00:12.50]First placeholder line\n");
    write(&lyrics.join("Second Song.txt"), "Second placeholder line\n");
    // Second Song was timed before MusicBrainz knew it, keyed by its name.
    let model = run::model_name(true);
    let before = Recording { title: "Second Song".into(), artist: Some("Other Singer".into()), ..Default::default() };
    let earlier = out.join(timing::file_name(&before, &["Second placeholder line"], &model));
    write(
        &earlier,
        &json!({"format": "velvet-syllables/1", "recording": {"title": "Second Song"}, "lines": [{"t": 1}]})
            .to_string(),
    );

    let replies = || {
        vec![
            ("recording".to_string(), json!({"recordings": [{"id": MBID, "score": 100}]})),
            (format!("recording/{MBID}"), recording_reply(MBID)),
        ]
    };
    let mut fake = Fake(vec![]);
    let (client, asked) = canned(replies());
    let outcomes = sweep(&folder, &lyrics, &out, client, &mut fake);
    assert_eq!(fake.0, ["Placeholder Song"]);
    assert_eq!((outcomes["timed"], outcomes["already timed"], outcomes["no lyrics"]), (1, 1, 1));
    // Each file was searched once; the MBID is in every timing file now, the old one renamed for it.
    assert_eq!(paths(&asked).iter().filter(|p| *p == "recording").count(), 3);
    assert!(!earlier.exists());
    let docs = documents(&out);
    assert_eq!(docs.len(), 2);
    assert!(docs.iter().all(|d| d["recording"]["musicbrainzRecordingId"] == MBID));
    assert_eq!(docs.iter().find(|d| d["recording"]["title"] == "Second Song").unwrap()["lines"], json!([{"t": 1}]));

    // Again: nothing timed, MusicBrainz not asked.
    let (client, asked) = canned(replies());
    let outcomes = sweep(&folder, &lyrics, &out, client, &mut fake);
    assert_eq!(fake.0, ["Placeholder Song"]);
    assert_eq!((outcomes["already timed"], outcomes["no lyrics"]), (2, 1));
    assert!(paths(&asked).is_empty());

    // A file replaced with another starts over.
    write(&folder.join("Other Singer - Second Song.m4a"), "a longer file");
    let (client, asked) = canned(replies());
    sweep(&folder, &lyrics, &out, client, &mut fake);
    assert_eq!(paths(&asked).len(), 2);
}

#[test]
fn a_song_timed_while_musicbrainz_was_down_is_identified_next_time() {
    let dir = tempfile::tempdir().unwrap();
    let (folder, lyrics, out) = (dir.path().join("Music"), dir.path().join("Lyrics"), dir.path().join("Timing"));
    write(&folder.join("Some Singer - Placeholder Song.m4a"), "a");
    write(&lyrics.join("Some Singer - Placeholder Song.lrc"), "[00:12.50]First placeholder line\n");
    let down = Client::with_transport(None, Box::new(|_: &str| Err("503 Service Unavailable".to_string())));
    let mut fake = Fake(vec![]);
    assert_eq!(sweep(&folder, &lyrics, &out, down, &mut fake)["timed"], 1);
    assert!(documents(&out)[0]["recording"].get("musicbrainzRecordingId").is_none());

    let (client, _) = canned(vec![
        ("recording".into(), json!({"recordings": [{"id": MBID, "score": 100}]})),
        (format!("recording/{MBID}"), recording_reply(MBID)),
    ]);
    assert_eq!(sweep(&folder, &lyrics, &out, client, &mut fake)["already timed"], 1);
    let docs = documents(&out);
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0]["recording"]["musicbrainzRecordingId"], MBID);
}
