//! Independent ONNX embedding backends. All inference and preprocessing runs in Rust.
use crate::{
    audio::{self, Audio},
    download::{self, BEATS, CLAP, CLAP2, MUSICFM, Pinned},
};
use ort::{session::Session, value::Tensor};
use serde_json::{Value, json};
use std::path::Path;

pub const CANDIDATES: [&str; 4] = ["clap2", "beats", "musicfm", "clap"];

pub fn spec(name: &str) -> Result<(&'static Pinned, u32, usize), String> {
    match name {
        "clap" => Ok((&CLAP, 48000, 512)),
        "clap2" => Ok((&CLAP2, 32000, 640)),
        "beats" => Ok((&BEATS, 16000, 768)),
        "musicfm" => Ok((&MUSICFM, 24000, 1024)),
        _ => Err(format!("Unknown sound model {name}; choose clap2, beats, musicfm, clap or all")),
    }
}

pub struct Sound {
    session: Session,
    name: String,
    load_seconds: f64,
}

impl Sound {
    pub fn load(folder: &Path, name: &str) -> Result<Self, String> {
        let started = std::time::Instant::now();
        let (pinned, _, _) = spec(name)?;
        download::ensure_feature_model(folder, pinned)?;
        let session = crate::models::session(&folder.join(format!("{}.onnx", pinned.name)), "cpu", false)?;
        if session.inputs().len() != 1 || session.outputs().len() != 1 {
            return Err(format!("{name} must have one input and one embedding output"));
        }
        Ok(Self { session, name: name.into(), load_seconds: started.elapsed().as_secs_f64() })
    }

    pub fn measure(&mut self, audio: &Audio) -> Result<Value, String> {
        let started = std::time::Instant::now();
        let (pinned, rate, dimensions) = spec(&self.name)?;
        let mono = audio::resample(&audio.mono(), audio.rate, rate);
        if mono.is_empty() || mono.iter().any(|s| !s.is_finite()) {
            return Err("Embedding models need finite non-empty audio".into());
        }
        let size = rate as usize * 10;
        let starts = window_starts(mono.len(), size);
        let mut mean = vec![0f32; dimensions];
        let mut windows = vec![];
        for &start in &starts {
            let samples = &mono[start..(start + size).min(mono.len())];
            let (shape, input) = match self.name.as_str() {
                "clap" => (vec![1, size], repeatpad(samples, size)),
                "clap2" => {
                    let mut wave = samples.to_vec();
                    wave.resize(wave.len().max(1024), 0.0);
                    (vec![1, wave.len()], wave)
                }
                "beats" => {
                    let mut wave = samples.to_vec();
                    wave.resize(size, 0.0);
                    (vec![1, 998, 128], super::frontend::beats(&wave))
                }
                "musicfm" => {
                    let mut wave = samples.to_vec();
                    wave.resize(size, 0.0);
                    (vec![1, 128, 1000], super::frontend::musicfm(&wave))
                }
                _ => unreachable!(),
            };
            let tensor = Tensor::from_array((shape, input)).map_err(|e| e.to_string())?;
            let name = self.session.inputs()[0].name().to_owned();
            let outputs = self.session.run(ort::inputs![name.as_str()=>tensor]).map_err(|e| e.to_string())?;
            let (_, values) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            if values.is_empty() || values.len() % dimensions != 0 || values.iter().any(|v| !v.is_finite()) {
                return Err(format!("{} returned invalid embeddings", self.name));
            }
            let rows = values.len() / dimensions;
            let mut vector = vec![0f32; dimensions];
            for row in values.chunks_exact(dimensions) {
                for (a, b) in vector.iter_mut().zip(row) {
                    *a += b / rows as f32;
                }
            }
            normalize(&mut vector)?;
            for (a, b) in mean.iter_mut().zip(&vector) {
                *a += b / starts.len() as f32;
            }
            windows.push(json!({"start":start as f64/rate as f64,"duration":samples.len() as f64/rate as f64,
                "pooledRows":rows,"vector":vector}));
        }
        normalize(&mut mean)?;
        Ok(
            json!({"model":pinned.model,"sha256":pinned.sha256,"license":if self.name=="beats" || self.name=="musicfm" {"MIT"} else {"Apache-2.0"},
            "method":"three-windows-mean-l2","sampleRate":rate,"dimensions":dimensions,
            "loadSeconds":self.load_seconds,"inferenceSeconds":started.elapsed().as_secs_f64(),
            "windows":windows,"vector":mean}),
        )
    }
}

fn normalize(values: &mut [f32]) -> Result<(), String> {
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm < 1e-8 || !norm.is_finite() {
        return Err("Model returned a zero or invalid embedding".into());
    }
    for value in values {
        *value /= norm;
    }
    Ok(())
}
fn window_starts(length: usize, size: usize) -> Vec<usize> {
    if length <= size { vec![0] } else { vec![0, (length - size) / 2, length - size] }
}
fn repeatpad(samples: &[f32], size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(size);
    if !samples.is_empty() {
        for _ in 0..size / samples.len() {
            out.extend_from_slice(samples);
        }
    }
    out.resize(size, 0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_and_repeat_padding_follow_the_model_contract() {
        assert_eq!(window_starts(240000, 480000), [0]);
        assert_eq!(window_starts(1440000, 480000), [0, 480000, 960000]);
        let padded = repeatpad(&vec![0.25; 170000], 480000);
        assert_eq!(padded.len(), 480000);
        assert!(padded[..340000].iter().all(|v| *v == 0.25));
        assert!(padded[340000..].iter().all(|v| *v == 0.0));
    }
    #[test]
    #[ignore = "requires the pinned ONNX research models; set VELVET_CLAP_TEST_MODELS"]
    fn real_onnx_embeddings_are_normalized_and_distinguish_signals() {
        let folder = std::env::var("VELVET_CLAP_TEST_MODELS").unwrap();
        for name in CANDIDATES {
            let mut model = Sound::load(Path::new(&folder), name).unwrap();
            let rate = spec(name).unwrap().1;
            let signal = |hz: f64| Audio {
                rate,
                channels: vec![
                    (0..rate * 2)
                        .map(|i| (0.2 * (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin()) as f32)
                        .collect(),
                ],
            };
            let a = model.measure(&signal(220.0)).unwrap();
            let b = model.measure(&signal(1760.0)).unwrap();
            let values =
                |v: &Value| v["vector"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
            let (a, b) = (values(&a), values(&b));
            assert_eq!(a.len(), spec(name).unwrap().2);
            assert!((a.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-5);
            let cosine = a.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>();
            println!("{name}: different-tone cosine {cosine}");
            assert!(cosine < 0.999, "{name}: {cosine}");
            if name == "beats" || name == "musicfm" {
                let floats = |suffix: &str| {
                    std::fs::read(Path::new(&folder).join(format!("{name}-reference-{suffix}.f32")))
                        .unwrap()
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                let actual = model.measure(&Audio { rate, channels: vec![floats("wave")] }).unwrap();
                let reference = floats("output");
                let dimensions = spec(name).unwrap().2;
                let mut expected = vec![0f32; dimensions];
                for row in reference.chunks_exact(dimensions) {
                    for (a, b) in expected.iter_mut().zip(row) {
                        *a += b;
                    }
                }
                normalize(&mut expected).unwrap();
                let cosine = values(&actual).iter().zip(&expected).map(|(a, b)| a * (*b as f64)).sum::<f64>();
                println!("{name}: full Rust frontend + ONNX vs original cosine {cosine}");
                assert!(cosine > 0.9999, "{name}: {cosine}");
            }
        }
    }
}
