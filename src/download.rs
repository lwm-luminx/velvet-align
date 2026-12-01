//! The models velvet-align runs, downloaded from Hugging Face into the models folder the first time they're needed,
//! each checked against its pinned SHA-256. Both are third-party ONNX conversions of Meta's original weights, checked
//! against the PyTorch originals before they were pinned here (2026-12-01, on an M3):
//!
//! - wav2vec2: `facebook/wav2vec2-large-robust-ft-libri-960h` (Apache-2.0), converted by
//!   `darjusul/wav2vec2-ONNX-collection`. Same letter as PyTorch in every frame; logits within 5.7e-3.
//! - Demucs: `htdemucs` (MIT), converted by `StemSplitio/htdemucs-onnx`: the whole model, waveform in and stems out
//!   (its STFT and inverse inside the graph). Within 1.2e-4 of PyTorch's `model(mix)` on a 7.8 s segment.
//!
//! A folder holding other models (its JSON names another `model`) is left alone; one holding the earlier exports of
//! `wav2vec2-large-960h-lv60-self` and `htdemucs` is brought up to date, unless `VELVET_ALIGN_NO_DOWNLOAD=1`.

use std::io::{Read, Write};
use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// One model: its ONNX file on Hugging Face and the JSON velvet-align keeps beside it.
pub struct Pinned {
    /// `wav2vec2` or `htdemucs`: the file names in the models folder.
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
    /// The `model` the JSON records.
    pub model: &'static str,
    /// Models in a folder that these replace (the JSON's `model`), so an old folder is brought up to date.
    pub replaces: &'static [&'static str],
}

pub const WAV2VEC2: Pinned = Pinned {
    name: "wav2vec2",
    url: "https://huggingface.co/darjusul/wav2vec2-ONNX-collection/resolve/main/wav2vec2_onnx_models/\
          en_wav2vec2-large-robust-ft-libri-960h/model.onnx",
    sha256: "1e3a848d5acb66486e98f4e6f2ec4cb7a520b859fe296af0d331880ed623f6f8",
    bytes: 1_262_425_851,
    model: "facebook/wav2vec2-large-robust-ft-libri-960h",
    replaces: &["facebook/wav2vec2-large-960h-lv60-self"],
};

pub const HTDEMUCS: Pinned = Pinned {
    name: "htdemucs",
    url: "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs.onnx",
    sha256: "68d0bf16428ef66e692cdff8a9ccf28f1ef3f69440d57e58605a4cc55fcc5e74",
    bytes: 316_446_953,
    model: "htdemucs (StemSplitio/htdemucs-onnx)",
    replaces: &["htdemucs"],
};

/// The JSON beside each ONNX file: what `models::Characters` and `models::Demucs` read.
pub fn metadata(pinned: &Pinned) -> Value {
    let mut meta = if pinned.name == "wav2vec2" {
        // The model's own vocab.json (identical to facebook's), upper case letters, "|" between words.
        let letters = "<pad> <s> </s> <unk> | E T O A I N H S R L D U Y W M C G F P B K ' V J X Q Z";
        let vocabulary: serde_json::Map<String, Value> =
            letters.split(' ').enumerate().map(|(i, t)| (t.to_string(), json!(i))).collect();
        json!({
            "vocabulary": vocabulary, "sample_rate": 16000, "frame_seconds": 0.02, "normalize": true,
            "input": "input", "output": "output",
        })
    } else {
        json!({
            "graph": "waveform", "sample_rate": 44100, "segment_length": 343980,
            "sources": ["drums", "bass", "other", "vocals"], "input": "mix", "output": "stems",
        })
    };
    meta["model"] = json!(pinned.model);
    meta["source"] = json!(pinned.url);
    meta["sha256"] = json!(pinned.sha256);
    meta
}

/// Whether the folder needs this model: no ONNX file, no JSON, or the JSON of a model this one replaces (or of an
/// older pin of it).
pub fn needed(folder: &Path, pinned: &Pinned) -> bool {
    let json_path = folder.join(format!("{}.json", pinned.name));
    if !folder.join(format!("{}.onnx", pinned.name)).is_file() {
        return true;
    }
    let Some(meta) = std::fs::read_to_string(&json_path).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return true;
    };
    let model = meta.get("model").and_then(Value::as_str).unwrap_or_default();
    if pinned.replaces.contains(&model) {
        return true;
    }
    model == pinned.model && meta.get("sha256").and_then(Value::as_str) != Some(pinned.sha256)
}

/// Downloads what the folder needs (see [`needed`]), checking each file's SHA-256 before it replaces anything.
/// `VELVET_ALIGN_NO_DOWNLOAD=1` uses the folder as it is.
pub fn ensure(folder: &Path) -> Result<(), String> {
    if std::env::var("VELVET_ALIGN_NO_DOWNLOAD").as_deref() == Ok("1") {
        return Ok(());
    }
    for pinned in [&WAV2VEC2, &HTDEMUCS] {
        if needed(folder, pinned) && !adopt(folder, pinned)? {
            fetch(folder, pinned)?;
        }
    }
    Ok(())
}

/// Takes an ONNX file that's already in the folder without its JSON (an app downloaded it, as Velvet Display and
/// Arbiter do with their own progress) when its SHA-256 is the pinned one: writes the JSON, so it isn't downloaded
/// again. False when there's nothing to take.
pub fn adopt(folder: &Path, pinned: &Pinned) -> Result<bool, String> {
    let onnx = folder.join(format!("{}.onnx", pinned.name));
    let json_path = folder.join(format!("{}.json", pinned.name));
    if json_path.exists() || std::fs::metadata(&onnx).map(|m| m.len()).ok() != Some(pinned.bytes) {
        return Ok(false);
    }
    let mut file = std::fs::File::open(&onnx).map_err(|e| format!("{}: {e}", onnx.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buffer).map_err(|e| format!("{}: {e}", onnx.display()))?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    if hex::encode(hash.finalize()) != pinned.sha256 {
        return Ok(false);
    }
    write_metadata(folder, pinned)?;
    Ok(true)
}

fn write_metadata(folder: &Path, pinned: &Pinned) -> Result<(), String> {
    let json_path = folder.join(format!("{}.json", pinned.name));
    let text = serde_json::to_string_pretty(&metadata(pinned)).unwrap() + "\n";
    std::fs::write(&json_path, text).map_err(|e| format!("{}: {e}", json_path.display()))
}

fn fetch(folder: &Path, pinned: &Pinned) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let target = folder.join(format!("{}.onnx", pinned.name));
    let partial = folder.join(format!("{}.onnx.part", pinned.name));
    eprintln!(
        "Downloading {} ({} MB) from Hugging Face into {}…",
        pinned.model,
        pinned.bytes / 1_000_000,
        folder.display()
    );
    let failed = |e: String| format!("Downloading {}: {e}", pinned.url);
    let reply = ureq::get(pinned.url)
        .header("User-Agent", concat!("velvet-align/", env!("CARGO_PKG_VERSION")))
        .call()
        .map_err(|e| failed(e.to_string()))?;
    let mut body = reply.into_body().into_reader();
    let mut file = std::fs::File::create(&partial).map_err(|e| format!("{}: {e}", partial.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let (mut done, mut shown) = (0u64, 0u64);
    loop {
        let n = body.read(&mut buffer).map_err(|e| failed(e.to_string()))?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        file.write_all(&buffer[..n]).map_err(|e| format!("{}: {e}", partial.display()))?;
        done += n as u64;
        if done * 10 / pinned.bytes.max(1) > shown {
            shown = done * 10 / pinned.bytes.max(1);
            eprintln!("  {}%", shown * 10);
        }
    }
    drop(file);
    let digest = hex::encode(hash.finalize());
    if digest != pinned.sha256 {
        let _ = std::fs::remove_file(&partial);
        return Err(failed(format!("its SHA-256 is {digest}, not the pinned {}", pinned.sha256)));
    }
    std::fs::rename(&partial, &target).map_err(|e| format!("{}: {e}", target.display()))?;
    write_metadata(folder, pinned)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder_with(name: &str, meta: Option<Value>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(format!("{name}.onnx")), b"onnx").unwrap();
        if let Some(meta) = meta {
            std::fs::write(dir.path().join(format!("{name}.json")), meta.to_string()).unwrap();
        }
        dir
    }

    #[test]
    fn the_vocabulary_has_every_letter_once() {
        let meta = metadata(&WAV2VEC2);
        let vocabulary = meta["vocabulary"].as_object().unwrap();
        assert_eq!(vocabulary.len(), 32);
        assert_eq!(vocabulary["<pad>"], 0);
        assert_eq!(vocabulary["|"], 4);
        assert_eq!(vocabulary["'"], 26);
        for c in 'A'..='Z' {
            assert!(vocabulary.contains_key(&c.to_string()), "{c}");
        }
        let mut ids: Vec<u64> = vocabulary.values().map(|v| v.as_u64().unwrap()).collect();
        ids.sort();
        assert_eq!(ids, (0..32).collect::<Vec<_>>());
    }

    #[test]
    fn a_folder_is_brought_up_to_date_but_other_models_are_left_alone() {
        let empty = tempfile::tempdir().unwrap();
        assert!(needed(empty.path(), &WAV2VEC2));
        assert!(needed(folder_with("wav2vec2", None).path(), &WAV2VEC2));
        let old = json!({"model": "facebook/wav2vec2-large-960h-lv60-self", "sha256": "fa75"});
        assert!(needed(folder_with("wav2vec2", Some(old)).path(), &WAV2VEC2));
        assert!(needed(folder_with("htdemucs", Some(json!({"model": "htdemucs"}))).path(), &HTDEMUCS));
        let older_pin = json!({"model": WAV2VEC2.model, "sha256": "0000"});
        assert!(needed(folder_with("wav2vec2", Some(older_pin)).path(), &WAV2VEC2));
        assert!(!needed(folder_with("wav2vec2", Some(metadata(&WAV2VEC2))).path(), &WAV2VEC2));
        assert!(!needed(folder_with("htdemucs", Some(metadata(&HTDEMUCS))).path(), &HTDEMUCS));
        let custom = json!({"model": "my own export", "vocabulary": {}});
        assert!(!needed(folder_with("wav2vec2", Some(custom)).path(), &WAV2VEC2));
    }

    #[test]
    fn a_file_the_app_downloaded_is_taken_when_its_sha256_is_the_pin() {
        let bytes = b"stand-in model".to_vec();
        let pinned = Pinned {
            name: "wav2vec2",
            url: "https://example.invalid/model.onnx",
            sha256: Box::leak(hex::encode(Sha256::digest(&bytes)).into_boxed_str()),
            bytes: bytes.len() as u64,
            model: "stand-in",
            replaces: &[],
        };
        let dir = tempfile::tempdir().unwrap();
        assert!(!adopt(dir.path(), &pinned).unwrap(), "nothing there");
        std::fs::write(dir.path().join("wav2vec2.onnx"), &bytes).unwrap();
        assert!(adopt(dir.path(), &pinned).unwrap());
        assert!(!needed(dir.path(), &pinned));
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("wav2vec2.json")).unwrap()).unwrap();
        assert_eq!(meta["sha256"], pinned.sha256);
        assert!(!adopt(dir.path(), &pinned).unwrap(), "already has its JSON");

        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("wav2vec2.onnx"), b"something else").unwrap();
        assert!(!adopt(other.path(), &pinned).unwrap(), "another file");
        assert!(!other.path().join("wav2vec2.json").exists());
    }
}
