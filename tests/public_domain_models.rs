//! velvet-align end to end, with the models, on public domain recordings (tests/public_domain): Demucs separates the
//! vocals, wav2vec2 and the CTC aligner time the words. Slow, and needs the ONNX models and ONNX Runtime (see the
//! README's Models section), so it runs only with VELVET_ALIGN_MODELS=1:
//!
//!     cargo run --example fetch_public_domain && VELVET_ALIGN_MODELS=1 cargo test --release --test public_domain_models -- --nocapture

#[path = "common/public_domain.rs"]
mod public_domain;

use std::process::Command;

use serde_json::Value;

// Old cylinders are noisy and the singers sometimes change the words, so these are floors, not targets. A song can
// set its own floor (min_clean_share in songs.json) when its recording is too faint for the model.
const MIN_TIMED_SHARE: f64 = 0.8;
const REFERENCE_TOLERANCE: f64 = 0.5;

#[test]
fn public_domain_recordings_are_timed() {
    if std::env::var("VELVET_ALIGN_MODELS").as_deref() != Ok("1") {
        eprintln!("skipped: the models run only with VELVET_ALIGN_MODELS=1");
        return;
    }
    for song in public_domain::songs().into_iter().filter(|s| s["recording"].is_object()) {
        let id = song["id"].as_str().unwrap().to_string();
        if !public_domain::audio_path(&song).exists() || !public_domain::lyrics_path(&song).exists() {
            public_domain::fetch(false, std::slice::from_ref(&id)).unwrap();
        }
        for separate in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("Timing");
            let mut command = Command::new(env!("CARGO_BIN_EXE_velvet-align"));
            command
                .arg("--audio")
                .arg(public_domain::audio_path(&song))
                .args(["--title", song["title"].as_str().unwrap()])
                .args(["--artist", song["recording"]["performer"].as_str().unwrap()])
                .arg("--lyrics")
                .arg(public_domain::lyrics_path(&song))
                .arg("--out")
                .arg(&out)
                .args(["--no-musicbrainz", "--no-audiencekit"]);
            if !separate {
                command.arg("--no-separate");
            }
            let status = command.status().unwrap();
            assert!(status.success(), "{id}: {status}");
            let files: Vec<_> = std::fs::read_dir(&out)
                .unwrap()
                .filter_map(|e| Some(e.ok()?.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "json"))
                .collect();
            assert_eq!(files.len(), 1);
            let document: Value = serde_json::from_str(&std::fs::read_to_string(&files[0]).unwrap()).unwrap();
            let bytes = std::fs::metadata(&files[0]).unwrap().len() as usize;
            let pretty = velvet_align::timing::to_json_text(&document).len();
            eprintln!("{id}: {bytes} bytes compact, {pretty} indented");
            assert!(bytes < pretty);
            let lines = document["lines"].as_array().unwrap();
            let sung: Vec<&Value> = lines.iter().filter(|l| !l["syllables"].as_array().unwrap().is_empty()).collect();
            assert!(!sung.is_empty(), "{id}: no sung lines");
            let starts: Vec<f64> = sung.iter().map(|l| l["start"].as_f64().unwrap()).collect();
            eprintln!("{id} ({}): line starts {starts:?}", if separate { "vocal stem" } else { "whole mix" });
            assert!(starts.windows(2).all(|w| w[0] <= w[1]));
            let clean = sung.iter().filter(|l| l.get("flag").is_none()).count();
            let floor = song["min_clean_share"].as_f64().unwrap_or(MIN_TIMED_SHARE);
            eprintln!("{id}: {clean} of {} lines clean (floor {floor})", sung.len());
            assert!(clean as f64 >= floor * sung.len() as f64, "{id}: {clean} of {} lines clean", sung.len());
            for line in &sung {
                let syllables = line["syllables"].as_array().unwrap();
                assert!(syllables.len() <= 120);
                assert!(syllables.windows(2).all(|w| w[0]["start"].as_f64() < w[1]["start"].as_f64()));
            }
            // The melody contour stays on the sung lines and holds no blips.
            if let Some((pitch, timed)) = velvet_align::pitch_stats::parts(&document) {
                let config = velvet_align::pitch::PitchConfig::default();
                let stats = velvet_align::pitch_stats::measure(&pitch, &timed, &config);
                eprintln!("{}", velvet_align::pitch_stats::row(&id, &stats));
                assert!(stats.off_lyric_share() < 0.01, "{id}: {:.3} off-lyric", stats.off_lyric_share());
                assert_eq!(stats.blips, 0, "{id}: blips");
            }
            // The venue's own text file is the source, so the TTML copy is kept.
            assert!(files[0].with_extension("ttml").exists());
            if let Some(reference) = song["reference"]["line_starts"].as_array() {
                // Line starts measured by ear on this recording, one per sung line.
                assert_eq!(reference.len(), starts.len());
                for (r, s) in reference.iter().zip(&starts) {
                    assert!((r.as_f64().unwrap() - s).abs() <= REFERENCE_TOLERANCE, "{id}: {r} vs {s}");
                }
            }
        }
    }
}
