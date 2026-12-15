//! The command line: its exit codes and what it says when it can't time a song.

use std::process::Command;

fn run(args: &[&str], home: &std::path::Path) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_velvet-align"))
        .args(args)
        .env("HOME", home)
        .env_remove("MUSIXMATCH_API_KEY")
        .output()
        .unwrap();
    (
        out.status.code().unwrap(),
        String::from_utf8_lossy(&out.stdout).into(),
        String::from_utf8_lossy(&out.stderr).into(),
    )
}

#[test]
fn it_explains_missing_lyrics() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("song.m4a");
    std::fs::write(&audio, b"").unwrap();
    let timing = dir.path().join("Timing");
    let (code, _, err) = run(
        &[
            "--audio",
            audio.to_str().unwrap(),
            "--title",
            "Nothing",
            "--lyrics-folder",
            dir.path().to_str().unwrap(),
            "--out",
            timing.to_str().unwrap(),
            "--no-audiencekit",
            "--no-musicbrainz",
        ],
        dir.path(),
    );
    assert_eq!(code, 3);
    assert!(err.contains("No lyrics"), "{err}");
}

#[test]
fn a_folder_refuses_one_song_flags() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().to_str().unwrap();
    assert_eq!(run(&["--folder", path, "--title", "Popular"], dir.path()).0, 2);
    let audio = dir.path().join("a.m4a");
    assert_eq!(run(&["--audio", audio.to_str().unwrap(), "--dry-run"], dir.path()).0, 2);
    // One source only.
    assert_eq!(run(&["--audio", "a.m4a", "--folder", path], dir.path()).0, 2);
}

#[test]
fn a_dry_run_says_what_it_would_time() {
    let dir = tempfile::tempdir().unwrap();
    let (set, lyrics) = (dir.path().join("Set"), dir.path().join("Lyrics"));
    std::fs::create_dir_all(&set).unwrap();
    std::fs::create_dir_all(&lyrics).unwrap();
    std::fs::write(set.join("Some Singer - Placeholder Song.m4a"), b"").unwrap();
    std::fs::write(lyrics.join("Placeholder Song.txt"), "First placeholder line\n").unwrap();
    let (code, out, _) = run(
        &[
            "--folder",
            set.to_str().unwrap(),
            "--lyrics-folder",
            lyrics.to_str().unwrap(),
            "--out",
            dir.path().join("Timing").to_str().unwrap(),
            "--no-audiencekit",
            "--no-musicbrainz",
            "--dry-run",
        ],
        dir.path(),
    );
    assert_eq!(code, 0);
    assert!(out.contains("Would time: to time 1") && out.contains("to time: Some Singer - Placeholder Song"), "{out}");
}

#[test]
fn quality_orders_existing_files_and_locates_bad_regions_without_models() {
    use serde_json::{Value, json};
    let dir = tempfile::tempdir().unwrap();
    let save = |name: &str, lines: Value| {
        let doc = json!({"format":"velvet-syllables/1", "recording":{"title":name}, "lines":lines});
        std::fs::write(dir.path().join(format!("{name}.json")), doc.to_string()).unwrap();
    };
    let good = json!({"start":9.99,"syllables":[{"length":1}]});
    let drift = json!({"start":10.0,"flag":"drift","syllables":[{"length":2}]});
    let miss = json!({"start":41.0,"flag":"mismatch","syllables":[{"length":3}]});
    save("empty", json!([{"syllables":[]}]));
    save("threshold", json!([good, good, good, good, drift]));
    save("poor", json!([good,{"syllables":[]},drift,miss]));
    std::fs::write(dir.path().join("unrelated.json"), "{}").unwrap();
    let (code, stdout, err) = run(&["--quality", dir.path().to_str().unwrap()], dir.path());
    assert_eq!(code, 0, "{err}");
    let report: Vec<Value> = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report.len(), 3);
    assert_eq!(report[0]["title"], "poor");
    assert_eq!(report[0]["qualityScore"], 33.333);
    assert_eq!(report[0]["poorQuality"], true);
    assert_eq!(report[0]["flaggedLines"], 2);
    assert_eq!(
        report[0]["qualityTimeline"],
        json!([
            {"start":0,"end":10,"score":100.0,"lines":1},
            {"start":10,"end":20,"score":0.0,"lines":1,"drift":1,"mismatch":0,"flagged":[2]},
            {"start":40,"end":50,"score":0.0,"lines":1,"drift":0,"mismatch":1,"flagged":[3]}
        ])
    );
    assert_eq!(report[1]["qualityScore"], 80.0);
    assert_eq!(report[1]["poorQuality"], false);
    assert_eq!(report[2]["qualityScore"], Value::Null);
    assert_eq!(report[2]["poorQuality"], Value::Null);
    assert_eq!(report[2]["qualityTimeline"], json!([]));
}
