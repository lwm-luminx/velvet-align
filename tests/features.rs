use serde_json::{Value, json};
use std::path::Path;
use velvet_align::{
    features,
    run::{self, Aligner, Job, Options, Session, Song},
    timing::Line,
};

#[derive(Default)]
struct Fake {
    calls: usize,
    fail_beats: bool,
}
impl Aligner for Fake {
    fn lines(&mut self, _: &Job, _: bool) -> Result<Vec<Line>, String> {
        Ok(vec![])
    }
    fn features(&mut self, _: &Path, _: bool, models: &[String], cached: Option<&Value>) -> Result<Value, String> {
        self.calls += 1;
        let mut doc = cached.cloned().unwrap_or_else(|| json!({"energy":{},"soundEmbeddings":{}}));
        doc["errors"] = json!({});
        for model in models {
            if self.fail_beats && model == "beats" {
                doc["errors"][model] = json!("unavailable");
            } else {
                doc["soundEmbeddings"][model] = json!({"model":features::sound_model_id(model),"vector":[1.0,0.0]});
            }
        }
        Ok(doc)
    }
}

#[test]
fn feature_cache_resumes_partial_work_and_invalidates_replaced_audio() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("song.wav");
    std::fs::write(&audio, b"first").unwrap();
    let song = Song { audio: audio.clone(), ..Default::default() };
    let options = Options {
        out: Some(dir.path().join("Timing")),
        features: true,
        sound_models: vec!["clap2".into(), "beats".into()],
        ..Default::default()
    };
    let mut fake = Fake { fail_beats: true, ..Default::default() };
    assert!(features::extract(&song, &options, &mut fake, None).is_err());
    let path = features::output_path(&audio, &options.out());
    let doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(doc["analysis"]["soundEmbeddings"]["clap2"]["vector"], json!([1.0, 0.0]));
    fake.fail_beats = false;
    features::extract(&song, &options, &mut fake, None).unwrap();
    features::extract(&song, &options, &mut fake, None).unwrap();
    assert_eq!(fake.calls, 2);
    std::fs::write(&audio, b"replaced audio with different size").unwrap();
    features::extract(&song, &options, &mut fake, None).unwrap();
    assert_eq!(fake.calls, 3);
    let force = Options { force: true, ..options };
    features::extract(&song, &force, &mut fake, None).unwrap();
    assert_eq!(fake.calls, 4);
}

#[test]
fn no_lyrics_does_not_block_features_and_features_only_never_requests_words() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("Music");
    std::fs::create_dir(&folder).unwrap();
    std::fs::write(folder.join("Wordless.wav"), b"fake").unwrap();
    let options = Options {
        out: Some(dir.path().join("Timing")),
        features: true,
        features_only: true,
        no_embeddings: true,
        ..Default::default()
    };
    let mut session = Session::new(options);
    session.proxy.requests = dir.path().join("Requests");
    let mut fake = Fake::default();
    assert_eq!(run::run_batch(&mut session, &mut fake, &folder, None, None, None).unwrap(), 0);
    assert_eq!(fake.calls, 1);
    assert!(!session.proxy.requests.exists());
    session.options.features_only = false;
    session.options.no_audiencekit = true;
    session.options.no_musicbrainz = true;
    assert_eq!(run::run_batch(&mut session, &mut fake, &folder, None, None, None).unwrap(), 0);
    assert_eq!(fake.calls, 1, "existing features should be reused even without lyrics");
}

#[cfg(feature = "models")]
#[test]
fn cli_extracts_real_audio_without_models_and_continues_after_a_bad_file() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("Music");
    std::fs::create_dir(&folder).unwrap();
    let audio = folder.join("Tone.wav");
    let rate = 16000u32;
    let samples: Vec<i16> = (0..rate * 2)
        .map(|i| (8000.0 * (std::f64::consts::TAU * 440.0 * i as f64 / rate as f64).sin()) as i16)
        .collect();
    let size = (samples.len() * 2) as u32;
    let mut bytes = Vec::new();
    bytes.extend(b"RIFF");
    bytes.extend((36 + size).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.extend(rate.to_le_bytes());
    bytes.extend((rate * 2).to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend(size.to_le_bytes());
    for s in samples {
        bytes.extend(s.to_le_bytes());
    }
    std::fs::write(&audio, &bytes).unwrap();
    std::fs::write(folder.join("Bad.wav"), b"not audio").unwrap();
    let out = dir.path().join("Timing");
    let run = || {
        std::process::Command::new(env!("CARGO_BIN_EXE_velvet-align"))
            .args(["--features-only", "--no-separate", "--no-embeddings", "--folder"])
            .arg(&folder)
            .arg("--out")
            .arg(&out)
            .env("VELVET_ALIGN_NO_DOWNLOAD", "1")
            .output()
            .unwrap()
    };
    let result = run();
    assert_eq!(result.status.code(), Some(1));
    let target = features::output_path(&audio, &out);
    let first = std::fs::read(&target).unwrap();
    let doc: Value = serde_json::from_slice(&first).unwrap();
    assert!(doc["analysis"]["energy"]["loudnessLufs"].as_f64().unwrap().is_finite());
    assert!((doc["analysis"]["voice"]["medianHz"].as_f64().unwrap() - 440.0).abs() < 2.0);
    std::fs::remove_file(folder.join("Bad.wav")).unwrap();
    assert!(run().status.success());
    assert_eq!(std::fs::read(&target).unwrap(), first);
    assert_eq!(std::fs::read(&audio).unwrap(), bytes);
}

#[test]
fn timing_bridge_preserves_words_and_rejects_stale_audio() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("song.wav");
    std::fs::write(&audio, b"audio").unwrap();
    let options = Options { out: Some(dir.path().into()), no_embeddings: true, ..Default::default() };
    let song = Song { audio: audio.clone(), ..Default::default() };
    let path = features::extract(&song, &options, &mut Fake::default(), None).unwrap();
    let mut doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    doc["analysis"]["bass"] = json!({"rate":20,"frames":[28,null]});
    doc["analysis"]["rhythm"] = json!({"bpm":120,"beats":[0,0.5],"beatsPerBar":null,"downbeats":[]});
    std::fs::write(path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let original = json!({"lines":[{"digest":"unchanged"}],"pitch":{"rate":20,"frames":[60]}});
    let mut timing = original.clone();
    features::attach_to_timing(&mut timing, &audio, dir.path());
    assert_eq!(timing["lines"], original["lines"]);
    assert_eq!(timing["pitch"], original["pitch"]);
    assert_eq!(timing["bass"]["frames"][0], 28);
    assert!(timing["rhythm"]["beatsPerBar"].is_null());
    std::fs::write(&audio, b"different recording").unwrap();
    let mut stale = original.clone();
    features::attach_to_timing(&mut stale, &audio, dir.path());
    assert_eq!(stale, original);
}
