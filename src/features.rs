//! Native audio measurements, independent of lyrics. Feature files are local, versioned and resumable.
//! These DSP descriptors are deliberately not labelled as CLAP/MERT embeddings or CREPE predictions.

use crate::{
    library::Library,
    run::{Aligner, Options, Song},
    timing::Recording,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "velvet-features/1";
pub const MODEL: &str = "velvet-native/spectral-flux-ebur128-yin-research/4";

pub fn sound_model_id(name: &str) -> Option<&'static str> {
    match name {
        "clap2" => Some(crate::download::CLAP2.model),
        "beats" => Some(crate::download::BEATS.model),
        "musicfm" => Some(crate::download::MUSICFM.model),
        "clap" => Some(crate::download::CLAP.model),
        _ => None,
    }
}

fn stamp(path: &Path) -> Result<Value, String> {
    let m = std::fs::metadata(path).map_err(|e| e.to_string())?;
    let time =
        m.modified().map_err(|e| e.to_string())?.duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?;
    Ok(json!({"bytes": m.len(), "modifiedSeconds": time.as_secs(), "modifiedNanos": time.subsec_nanos()}))
}

pub fn output_path(audio: &Path, out: &Path) -> PathBuf {
    let path = std::fs::canonicalize(audio).unwrap_or_else(|_| audio.to_path_buf());
    out.join("Features").join(format!("{}.json", crate::text::sha(&path.to_string_lossy(), 32)))
}

/// Attach only fresh measurements for this source. Timing documents remain usable without a sidecar loader.
pub fn attach_to_timing(document: &mut Value, audio: &Path, out: &Path) {
    let Ok(bytes) = std::fs::read(output_path(audio, out)) else { return };
    let Ok(features) = serde_json::from_slice::<Value>(&bytes) else { return };
    if features["format"] != FORMAT
        || features["model"] != MODEL
        || stamp(audio).ok().as_ref() != Some(&features["source"]["stamp"])
    {
        return;
    }
    let analysis = &features["analysis"];
    for key in ["bass", "rhythm"] {
        if analysis[key].is_object() {
            // Silence has no tempo and must not create an undecodable Rhythm.
            if key == "rhythm" && !analysis[key]["bpm"].as_f64().is_some_and(|v| v > 0.0) {
                continue;
            }
            document[key] = analysis[key].clone();
        }
    }
    if document["pitch"].is_null() && analysis["pitch"].is_object() {
        document["pitch"] = analysis["pitch"].clone();
    }
}

fn refresh_timing(audio: &Path, out: &Path, library: Option<&Library>) -> Result<(), String> {
    let Some(file) = library.and_then(|l| l.entry(audio)).and_then(|e| e.get("timed")).and_then(Value::as_str) else {
        return Ok(());
    };
    let path = out.join(file);
    let Ok(bytes) = std::fs::read(&path) else { return Ok(()) };
    let Ok(mut document) = serde_json::from_slice::<Value>(&bytes) else { return Ok(()) };
    let original = document.clone();
    attach_to_timing(&mut document, audio, out);
    if original != document {
        let temporary = path.with_extension("partial");
        std::fs::write(&temporary, crate::timing::to_json_text(&document)).map_err(|e| e.to_string())?;
        std::fs::rename(temporary, path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// A separate cache from lyric timings: no-lyrics and already-timed tracks still get their audio measured.
pub fn extract(
    song: &Song,
    options: &Options,
    aligner: &mut dyn Aligner,
    library: Option<&Library>,
) -> Result<PathBuf, String> {
    let target = output_path(&song.audio, &options.out());
    let input_stamp = stamp(&song.audio)?;
    let separate = !options.no_separate;
    let models = options.sound_models();
    let cached =
        std::fs::read(&target).ok().and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()).filter(|doc| {
            !options.force
                && doc["format"] == FORMAT
                && doc["model"] == MODEL
                && doc["source"]["stamp"] == input_stamp
                && doc["separated"] == separate
                && doc["analysis"].is_object()
        });
    if cached.as_ref().is_some_and(|doc| {
        models.iter().all(|name| {
            doc["analysis"]["soundEmbeddings"][name]["vector"].is_array()
                && doc["analysis"]["soundEmbeddings"][name]["model"].as_str() == sound_model_id(name)
        })
    }) {
        if !options.dry_run {
            refresh_timing(&song.audio, &options.out(), library)?;
        }
        return Ok(target);
    }
    if options.dry_run {
        println!("Would extract audio features: {}", song.audio.display());
        return Ok(target);
    }
    let mut recording = Recording {
        title: song.title.clone().unwrap_or_default(),
        artist: song.artist.clone(),
        album: song.album.clone(),
        isrc: song.isrc.clone(),
        musicbrainz_recording_id: song.mbid.clone(),
        spotify_track_ids: song.spotify_track_ids.clone(),
        ..Default::default()
    };
    crate::identity::read_tags(&song.audio, &mut recording);
    if let Some(identity) = library.and_then(|l| l.identity(&song.audio)) {
        crate::library::apply_identity(&identity, &mut recording);
    }
    let analysis = aligner.features(&song.audio, separate, &models, cached.as_ref().map(|d| &d["analysis"]))?;
    let errors = analysis["errors"].as_object().filter(|e| !e.is_empty()).cloned();
    // Don't cache measurements against a file that was replaced during the work.
    if stamp(&song.audio)? != input_stamp {
        return Err(format!("{} changed during extraction; run again", song.audio.display()));
    }
    let doc = json!({"format": FORMAT, "model": MODEL, "separated": separate, "soundModels": models,
        "source": {"path": std::fs::canonicalize(&song.audio).unwrap_or_else(|_| song.audio.clone()), "stamp": input_stamp},
        "recording": recording.to_json(), "analysis": analysis});
    std::fs::create_dir_all(target.parent().unwrap()).map_err(|e| e.to_string())?;
    let partial = target.with_extension("partial");
    std::fs::write(&partial, crate::timing::to_json_text(&doc)).map_err(|e| e.to_string())?;
    std::fs::rename(&partial, &target).map_err(|e| e.to_string())?;
    refresh_timing(&song.audio, &options.out(), library)?;
    println!("Audio features: {}", target.display());
    if let Some(errors) = errors {
        return Err(format!("Some embedding models failed (successful results saved): {}", Value::Object(errors)));
    }
    Ok(target)
}

#[cfg(feature = "models")]
pub mod dsp;
#[cfg(feature = "models")]
pub mod frontend;
#[cfg(feature = "models")]
pub mod sound;
