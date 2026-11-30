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
