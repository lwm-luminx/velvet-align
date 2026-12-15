//! The models, on this Mac, through ONNX Runtime (the same `libonnxruntime.dylib` Arbiter bundles, loaded at run
//! time, on the CPU unless `device` is "coreml"): Demucs (`htdemucs`) for the vocal stem and a wav2vec2 character model
//! (`facebook/wav2vec2-large-robust-ft-libri-960h`) for per-frame letter probabilities. No Python.
//!
//! The models folder holds what [`crate::download`] fetches from Hugging Face the first time (or what
//! `models/export_onnx.py` writes from the original PyTorch models):
//!
//! - `wav2vec2.onnx` (`input_values` [1, samples] -> `logits` [1, frames, vocabulary]; the JSON's `input` and
//!   `output` rename them) and `wav2vec2.json` (`{"vocabulary": {"<pad>": 0, "|": 4, "E": 5, ...},
//!   "sample_rate": 16000, "frame_seconds": 0.02, "normalize": true}`).
//! - `htdemucs.onnx` and `htdemucs.json` (`{"sample_rate": 44100, "segment_length": L, "sources": [...]}`), one of
//!   two graphs. With `"graph": "waveform"`, the whole model (`mix` [1, 2, L] -> `stems` [1, S, 2, L]). Otherwise the
//!   network between Demucs's spectrogram and its inverse (`mix` [1, 2, L], `mag` [1, 4, F, T] -> `spec`
//!   [1, S, 4, F, T], `wave` [1, S, 2, L]; the JSON adds `"nfft": 4096, "hop": 1024`), with the STFT and its inverse
//!   done here, as Demucs does them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ort::session::Session;
use ort::value::Tensor;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use serde_json::Value;

use crate::align::{self, Tokens};
use crate::audio::{self, Audio};
use crate::ctc::LogProbs;
use crate::pitch;
use crate::rhythm;
use crate::run::{self, Aligner, Job};
use crate::timing::{Line, Pitch, Rhythm};

pub const SAMPLE_RATE: u32 = 16000;
pub const CHUNK_SECONDS: usize = 30;

/// Where the models are: `--models`, else `VELVET_ALIGN_MODELS_DIR`, else Application Support.
pub fn models_folder(given: Option<&Path>) -> PathBuf {
    if let Some(p) = given {
        return p.to_path_buf();
    }
    if let Some(p) = std::env::var_os("VELVET_ALIGN_MODELS_DIR") {
        return p.into();
    }
    dirs::data_dir().unwrap_or_default().join("velvet-align").join("models")
}

static RUNTIME: std::sync::OnceLock<Result<ort::environment::Environment, String>> = std::sync::OnceLock::new();

fn runtime() -> Result<ort::environment::Environment, String> {
    RUNTIME.get_or_init(|| ort::init().with_name("velvet-align").build().map_err(|e| e.to_string())).clone()
}

/// Core ML only when asked for (`device` "coreml") and only for wav2vec2: on an M3 it gave Demucs a silent vocal stem,
/// moved wav2vec2's first lines by seconds and ran slower than the CPU. "auto" and "cpu" both run on the CPU.
pub(crate) fn session(path: &Path, device: &str, core_ml_ok: bool) -> Result<Session, String> {
    let environment = runtime()?;
    if !path.is_file() {
        return Err(format!("No model at {}: see the README's Models section", path.display()));
    }
    let mut builder = Session::builder(&environment).map_err(|e| e.to_string())?;
    #[cfg(target_os = "macos")]
    if core_ml_ok && device == "coreml" {
        use ort::ep::CoreML;
        builder = builder.with_execution_providers([CoreML::default().build()]).map_err(|e| e.to_string())?;
    }
    let _ = (device, core_ml_ok);
    builder.commit_from_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

// MARK: wav2vec2

/// Per-frame log probabilities of the model's letters (upper case A-Z, apostrophe, "|" between words).
pub struct Characters {
    session: Session,
    pub vocabulary: std::collections::HashMap<String, usize>,
    pub blank: usize,
    pub frame_seconds: f64,
    /// Each chunk to zero mean and unit variance first, as the model's feature extractor does.
    pub normalize: bool,
    input: String,
    output: String,
}

impl Tokens for Characters {
    fn token(&self, c: char) -> Option<usize> {
        if c == ' ' {
            return self.vocabulary.get("|").copied();
        }
        let upper: String = c.to_uppercase().collect();
        self.vocabulary.get(&upper).copied()
    }
}

impl Characters {
    pub fn load(folder: &Path, device: &str) -> Result<Characters, String> {
        let meta = read_json(&folder.join("wav2vec2.json"))?;
        let vocabulary: std::collections::HashMap<String, usize> = meta
            .get("vocabulary")
            .and_then(Value::as_object)
            .ok_or("wav2vec2.json has no vocabulary")?
            .iter()
            .filter_map(|(k, v)| v.as_u64().map(|v| (k.clone(), v as usize)))
            .collect();
        let blank = vocabulary.get("<pad>").copied().unwrap_or(0);
        let frame_seconds = meta.get("frame_seconds").and_then(Value::as_f64).unwrap_or(0.02);
        let normalize = meta.get("normalize").and_then(Value::as_bool).unwrap_or(true);
        let session = session(&folder.join("wav2vec2.onnx"), device, true)?;
        let name = |k: &str, default: &str| meta.get(k).and_then(Value::as_str).unwrap_or(default).to_string();
        let (input, output) = (name("input", "input_values"), name("output", "logits"));
        Ok(Characters { session, vocabulary, blank, frame_seconds, normalize, input, output })
    }

    /// Frames x vocabulary, in 30-second chunks, each normalized as Wav2Vec2FeatureExtractor does.
    pub fn log_probs(&mut self, samples: &[f32]) -> Result<LogProbs, String> {
        let step = CHUNK_SECONDS * SAMPLE_RATE as usize;
        let mut out = LogProbs::new(0, self.vocabulary.len().max(1), vec![]);
        let mut start = 0;
        let mut first = true;
        while start < samples.len().max(1) {
            crate::run::check_stop()?;
            let piece = &samples[start..(start + step).min(samples.len())];
            start += step;
            if piece.len() < SAMPLE_RATE as usize / 10 {
                continue;
            }
            let mean = piece.iter().map(|&x| x as f64).sum::<f64>() / piece.len() as f64;
            let var = piece.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / piece.len() as f64;
            let (mean, scale) = if self.normalize { (mean, 1.0 / (var + 1e-7).sqrt()) } else { (0.0, 1.0) };
            let input: Vec<f32> = piece.iter().map(|&x| ((x as f64 - mean) * scale) as f32).collect();
            let tensor = Tensor::from_array(([1usize, input.len()], input)).map_err(|e| e.to_string())?;
            let outputs = self.session.run(ort::inputs![self.input.as_str() => tensor]).map_err(|e| e.to_string())?;
            let (shape, logits) =
                outputs[self.output.as_str()].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (frames, vocabulary) = (shape[1] as usize, shape[2] as usize);
            if first {
                out = LogProbs::new(0, vocabulary, vec![]);
                first = false;
            }
            let mut values = Vec::with_capacity(frames * vocabulary);
            for row in logits.chunks(vocabulary) {
                let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
                let log_sum = max + sum.ln();
                values.extend(row.iter().map(|x| x - log_sum));
            }
            out.extend(&LogProbs::new(frames, vocabulary, values));
        }
        Ok(out)
    }
}

// MARK: Demucs

/// Demucs's STFT (`demucs.spec.spectro` inside `HTDemucs._spec`) and its inverse (`_ispec`).
pub struct Spectrogram {
    nfft: usize,
    hop: usize,
    window: Vec<f32>,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
}

/// Reflect padding (numpy/torch "reflect"), for a signal longer than the pads.
fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    if x.is_empty() {
        return vec![0.0; left + right];
    }
    let n = x.len() as isize;
    let at = |mut i: isize| -> f32 {
        if n == 1 {
            return x[0];
        }
        let period = 2 * (n - 1);
        i = i.rem_euclid(period);
        if i >= n {
            i = period - i;
        }
        x[i as usize]
    };
    (-(left as isize)..n + right as isize).map(at).collect()
}

/// Demucs's `pad1d`: reflect padding that zero-pads first when the signal is shorter than the pad.
fn pad1d_reflect(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    if x.is_empty() {
        return vec![0.0; left + right];
    }
    let length = x.len();
    let max_pad = left.max(right);
    if length <= max_pad {
        let extra = max_pad - length + 1;
        let extra_right = extra.min(right);
        let extra_left = extra - extra_right;
        let mut padded = vec![0f32; extra_left];
        padded.extend_from_slice(x);
        padded.extend(std::iter::repeat_n(0f32, extra_right));
        return reflect_pad(&padded, left - extra_left, right - extra_right);
    }
    reflect_pad(x, left, right)
}

impl Spectrogram {
    pub fn new(nfft: usize, hop: usize) -> Spectrogram {
        let mut planner = FftPlanner::new();
        // torch.hann_window(n): periodic.
        let window = (0..nfft)
            .map(|n| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / nfft as f64).cos()) as f32)
            .collect();
        Spectrogram {
            nfft,
            hop,
            window,
            forward: planner.plan_fft_forward(nfft),
            inverse: planner.plan_fft_inverse(nfft),
        }
    }

    /// One channel's `_spec`: [frequencies = nfft/2][frames = ceil(len/hop)], torch.stft normalized.
    pub fn spec(&self, x: &[f32]) -> Vec<Vec<Complex32>> {
        let (hl, nfft) = (self.hop, self.nfft);
        let le = x.len().div_ceil(hl);
        let pad = hl / 2 * 3;
        let x = pad1d_reflect(x, pad, pad + le * hl - x.len());
        // torch.stft(center=True, pad_mode="reflect").
        let x = reflect_pad(&x, nfft / 2, nfft / 2);
        let frames = 1 + (x.len() - nfft) / hl;
        assert_eq!(frames, le + 4);
        let norm = 1.0 / (nfft as f32).sqrt();
        let bins = nfft / 2;
        let mut out = vec![vec![Complex32::new(0.0, 0.0); le]; bins];
        let mut buffer = vec![Complex32::new(0.0, 0.0); nfft];
        for t in 2..2 + le {
            for (n, b) in buffer.iter_mut().enumerate() {
                *b = Complex32::new(x[t * hl + n] * self.window[n], 0.0);
            }
            self.forward.process(&mut buffer);
            for f in 0..bins {
                out[f][t - 2] = buffer[f] * norm;
            }
        }
        out
    }

    /// One channel's `_ispec(z, length)`: z is [nfft/2][frames].
    pub fn ispec(&self, z: &[Vec<Complex32>], length: usize) -> Vec<f32> {
        let (hl, nfft) = (self.hop, self.nfft);
        let frames_in = z.first().map_or(0, Vec::len);
        // F.pad(z, (0, 0, 0, 1)): a zero Nyquist bin; F.pad(z, (2, 2)): two empty frames each side.
        let frames = frames_in + 4;
        let pad = hl / 2 * 3;
        let le = hl * length.div_ceil(hl) + 2 * pad;
        let total = (frames - 1) * hl + nfft;
        let mut signal = vec![0f32; total];
        let mut envelope = vec![0f32; total];
        let scale = (nfft as f32).sqrt() / nfft as f32;
        let mut buffer = vec![Complex32::new(0.0, 0.0); nfft];
        for t in 0..frames {
            let column = t.checked_sub(2).filter(|c| *c < frames_in);
            for b in buffer.iter_mut() {
                *b = Complex32::new(0.0, 0.0);
            }
            if let Some(c) = column {
                // Hermitian: bins 0..nfft/2 given, nfft/2 is zero.
                for f in 0..nfft / 2 {
                    let v = z[f][c];
                    buffer[f] = v;
                    if f > 0 {
                        buffer[nfft - f] = v.conj();
                    }
                }
                // irfft ignores the imaginary part of the DC (and Nyquist) bin.
                buffer[0].im = 0.0;
                self.inverse.process(&mut buffer);
            }
            for n in 0..nfft {
                let w = self.window[n];
                signal[t * hl + n] += buffer[n].re * scale * w;
                envelope[t * hl + n] += w * w;
            }
        }
        // center=True: drop nfft/2 at the start; length=le.
        let start = nfft / 2;
        let x: Vec<f32> = (0..le)
            .map(|i| {
                let j = start + i;
                if j < total && envelope[j] > 1e-11 { signal[j] / envelope[j] } else { 0.0 }
            })
            .collect();
        x[pad..pad + length].to_vec()
    }
}

pub struct Demucs {
    session: Session,
    pub sample_rate: u32,
    pub segment_length: usize,
    pub sources: Vec<String>,
    /// The STFT done here, for the graph that leaves it out; None for the whole model (`"graph": "waveform"`).
    spectrogram: Option<Spectrogram>,
    input: String,
    output: String,
}

impl Demucs {
    pub fn load(folder: &Path, device: &str) -> Result<Demucs, String> {
        let meta = read_json(&folder.join("htdemucs.json"))?;
        let number = |k: &str| meta.get(k).and_then(Value::as_u64).ok_or(format!("htdemucs.json has no {k}"));
        let waveform = meta.get("graph").and_then(Value::as_str) == Some("waveform");
        let name = |k: &str, default: &str| meta.get(k).and_then(Value::as_str).unwrap_or(default).to_string();
        Ok(Demucs {
            session: session(&folder.join("htdemucs.onnx"), device, false)?,
            sample_rate: number("sample_rate")? as u32,
            segment_length: number("segment_length")? as usize,
            sources: meta
                .get("sources")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
                .unwrap_or_default(),
            spectrogram: if waveform {
                None
            } else {
                Some(Spectrogram::new(number("nfft")? as usize, number("hop")? as usize))
            },
            input: name("input", "mix"),
            output: name("output", "stems"),
        })
    }

    /// One segment (exactly `segment_length` samples a channel) through the network: each chosen source's two
    /// channels, in the order asked. The network gives every source in the one run, so asking for two costs one run.
    fn segment(&mut self, mix: &[Vec<f32>; 2], sources: &[usize]) -> Result<Vec<[Vec<f32>; 2]>, String> {
        let length = self.segment_length;
        let wave: Vec<f32> = mix.iter().flatten().copied().collect();
        let mix_tensor = Tensor::from_array(([1usize, 2, length], wave)).map_err(|e| e.to_string())?;
        let Some(spectrogram) = &self.spectrogram else {
            // The whole model: stems [1, S, 2, L].
            let outputs =
                self.session.run(ort::inputs![self.input.as_str() => mix_tensor]).map_err(|e| e.to_string())?;
            let (_, stems) = outputs[self.output.as_str()].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let channel =
                |source: usize, ch: usize| stems[(source * 2 + ch) * length..(source * 2 + ch + 1) * length].to_vec();
            return Ok(sources.iter().map(|&source| [channel(source, 0), channel(source, 1)]).collect());
        };
        let specs: Vec<Vec<Vec<Complex32>>> = mix.iter().map(|c| spectrogram.spec(c)).collect();
        let (freqs, frames) = (specs[0].len(), specs[0][0].len());
        // Complex as channels: [re0, im0, re1, im1].
        let mut mag = Vec::with_capacity(4 * freqs * frames);
        for spec in &specs {
            for part in 0..2 {
                for row in spec {
                    mag.extend(row.iter().map(|v| if part == 0 { v.re } else { v.im }));
                }
            }
        }
        let mag_tensor = Tensor::from_array(([1usize, 4, freqs, frames], mag)).map_err(|e| e.to_string())?;
        let outputs =
            self.session.run(ort::inputs!["mix" => mix_tensor, "mag" => mag_tensor]).map_err(|e| e.to_string())?;
        let (_, spec_out) = outputs["spec"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (_, wave_out) = outputs["wave"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let plane = freqs * frames;
        let mut all = Vec::with_capacity(sources.len());
        for &source in sources {
            let mut out: [Vec<f32>; 2] = [vec![], vec![]];
            for (ch, channel) in out.iter_mut().enumerate() {
                let base = (source * 4 + ch * 2) * plane;
                let z: Vec<Vec<Complex32>> = (0..freqs)
                    .map(|f| {
                        (0..frames)
                            .map(|t| {
                                Complex32::new(spec_out[base + f * frames + t], spec_out[base + plane + f * frames + t])
                            })
                            .collect()
                    })
                    .collect();
                let x = spectrogram.ispec(&z, length);
                let time = &wave_out[(source * 2 + ch) * length..(source * 2 + ch + 1) * length];
                *channel = x.iter().zip(time).map(|(a, b)| a + b).collect();
            }
            all.push(out);
        }
        Ok(all)
    }

    /// `apply_model(split=True, overlap=0.25, shifts=0)` for one source: overlapping segments, cross-faded with a
    /// triangle.
    pub fn separate(&mut self, mix: &[Vec<f32>; 2], source: &str) -> Result<[Vec<f32>; 2], String> {
        Ok(self.separate_many(mix, &[source])?.remove(0))
    }

    /// [`Demucs::separate`] for several sources from the same runs of the network: the vocals and the bass for one
    /// song cost one pass over it, not two.
    pub fn separate_many(&mut self, mix: &[Vec<f32>; 2], sources: &[&str]) -> Result<Vec<[Vec<f32>; 2]>, String> {
        let indices = sources
            .iter()
            .map(|&source| {
                self.sources.iter().position(|s| s == source).ok_or(format!("Demucs has no {source} source"))
            })
            .collect::<Result<Vec<usize>, String>>()?;
        let length = mix[0].len();
        let segment = self.segment_length;
        let stride = (0.75 * segment as f64) as usize;
        let weight: Vec<f32> = {
            let half = segment / 2;
            let mut w: Vec<f32> = (1..=half).map(|v| v as f32).collect();
            w.extend((1..=segment - half).rev().map(|v| v as f32));
            let max = w.iter().cloned().fold(0.0, f32::max);
            w.iter().map(|v| v / max).collect()
        };
        let mut outs = vec![[vec![0f32; length], vec![0f32; length]]; indices.len()];
        let mut sum = vec![0f32; length];
        let mut offset = 0;
        while offset < length {
            crate::run::check_stop()?;
            let chunk = segment.min(length - offset);
            // TensorChunk.padded: centred on the chunk, zeros outside the track.
            let delta = segment - chunk;
            let start = offset as isize - (delta / 2) as isize;
            let take = |c: &Vec<f32>| -> Vec<f32> {
                (0..segment as isize)
                    .map(|i| {
                        let j = start + i;
                        if j >= 0 && (j as usize) < length { c[j as usize] } else { 0.0 }
                    })
                    .collect()
            };
            let piece = [take(&mix[0]), take(&mix[1])];
            let results = self.segment(&piece, &indices)?;
            // center_trim to the chunk's length.
            let trim = delta / 2;
            for (out, result) in outs.iter_mut().zip(&results) {
                for ch in 0..2 {
                    for i in 0..chunk {
                        out[ch][offset + i] += weight[i] * result[ch][trim + i];
                    }
                }
            }
            for i in 0..chunk {
                sum[offset + i] += weight[i];
            }
            offset += stride;
        }
        for out in outs.iter_mut() {
            for ch in out.iter_mut() {
                for (v, s) in ch.iter_mut().zip(&sum) {
                    *v /= *s;
                }
            }
        }
        Ok(outs)
    }
}

/// The two channels Demucs takes: a mono file twice, the first two of more.
fn stereo(audio: &Audio) -> [Vec<f32>; 2] {
    match audio.channels.len() {
        0 => [vec![], vec![]],
        1 => [audio.channels[0].clone(), audio.channels[0].clone()],
        _ => [audio.channels[0].clone(), audio.channels[1].clone()],
    }
}

/// The models, loaded once for however many songs: a night's set reuses them.
type FeatureSamples = (PathBuf, bool, Vec<f32>, Option<(Vec<f32>, Vec<f32>)>);

pub struct OnnxAligner {
    folder: PathBuf,
    device: String,
    characters: Option<Characters>,
    demucs: Option<Demucs>,
    downloaded: bool,
    /// The song the features just separated: its path, whether it was separated, the vocals, and (when separated)
    /// the drums and the bass, so timing the same song reuses the one Demucs pass.
    feature_samples: Option<FeatureSamples>,
    sound: std::collections::HashMap<String, crate::features::sound::Sound>,
}

impl OnnxAligner {
    pub fn new(folder: Option<&Path>, device: &str) -> OnnxAligner {
        OnnxAligner {
            folder: models_folder(folder),
            device: device.into(),
            characters: None,
            demucs: None,
            downloaded: false,
            feature_samples: None,
            sound: std::collections::HashMap::new(),
        }
    }

    /// The models from Hugging Face, the first time (see [`crate::download`]).
    fn download(&mut self) -> Result<(), String> {
        if !self.downloaded {
            crate::download::ensure(&self.folder)?;
            self.downloaded = true;
        }
        Ok(())
    }

    /// The vocal stem, mono at 16 kHz: the backing track out of the way of the alignment.
    pub fn vocals(&mut self, path: &Path) -> Result<Vec<f32>, String> {
        let audio = audio::load(path)?;
        self.vocals_from_audio(&audio)
    }

    fn vocals_from_audio(&mut self, audio: &Audio) -> Result<Vec<f32>, String> {
        self.stem_from_audio(audio, "vocals")
    }

    fn stem_from_audio(&mut self, audio: &Audio, source: &str) -> Result<Vec<f32>, String> {
        Ok(self.stems_from_audio(audio, &[source])?.remove(0))
    }

    /// Several stems, mono at 16 kHz, from one separation of the song (Demucs is most of a song's time).
    fn stems_from_audio(&mut self, audio: &Audio, sources: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        if self.demucs.is_none() {
            self.download()?;
            self.demucs = Some(Demucs::load(&self.folder, &self.device)?);
        }
        let demucs = self.demucs.as_mut().unwrap();
        let [l, r] = stereo(audio);
        let mix =
            [audio::resample(&l, audio.rate, demucs.sample_rate), audio::resample(&r, audio.rate, demucs.sample_rate)];
        // Normalized by the mono reference, as the Python tool did.
        let reference: Vec<f32> = mix[0].iter().zip(&mix[1]).map(|(a, b)| (a + b) / 2.0).collect();
        let n = reference.len().max(2) as f64;
        let mean = reference.iter().map(|&x| x as f64).sum::<f64>() / n;
        let std = (reference.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() + 1e-8;
        let normalized = mix.map(|c| c.iter().map(|&x| ((x as f64 - mean) / std) as f32).collect::<Vec<f32>>());
        let stems = demucs.separate_many(&normalized, sources)?;
        let rate = demucs.sample_rate;
        Ok(stems
            .iter()
            .map(|stem| {
                let mono: Vec<f32> =
                    stem[0].iter().zip(&stem[1]).map(|(a, b)| (((*a + *b) as f64 / 2.0) * std + mean) as f32).collect();
                audio::resample(&mono, rate, SAMPLE_RATE)
            })
            .collect())
    }

    /// The whole mix, mono at 16 kHz, for when separation is off.
    pub fn mixed(&self, path: &Path) -> Result<Vec<f32>, String> {
        let audio = audio::load(path)?;
        Ok(audio::resample(&audio.mono(), audio.rate, SAMPLE_RATE))
    }

    fn time_frames(&mut self, job: &Job, probs: &LogProbs) -> Result<Vec<Line>, String> {
        let characters = self.characters()?;
        let aligned = align::align_lines(
            &job.words.lines,
            &job.words.times,
            probs,
            &*characters,
            characters.blank,
            characters.frame_seconds,
        );
        Ok(run::timed_lines(&job.words, &aligned))
    }

    pub fn characters(&mut self) -> Result<&mut Characters, String> {
        if self.characters.is_none() {
            self.download()?;
            eprintln!("Loading the models from {}…", self.folder.display());
            self.characters = Some(Characters::load(&self.folder, &self.device)?);
        }
        Ok(self.characters.as_mut().unwrap())
    }
}

impl Aligner for OnnxAligner {
    fn features(
        &mut self,
        path: &Path,
        separate: bool,
        models: &[String],
        cached: Option<&Value>,
    ) -> Result<Value, String> {
        self.feature_samples = None;
        let audio = audio::load(path)?;
        let mut result = if let Some(cached) = cached {
            cached.clone()
        } else {
            // The vocals, drums and bass from one separation: Demucs runs the whole song once, not once a stem.
            let (samples, others) = if separate {
                let mut stems = self.stems_from_audio(&audio, &["vocals", "drums", "bass"])?.into_iter();
                let vocals = stems.next().unwrap_or_default();
                (vocals, stems.next().zip(stems.next()))
            } else {
                (audio::resample(&audio.mono(), audio.rate, SAMPLE_RATE), None)
            };
            let bass = others.as_ref().map(|(_, bass)| bass);
            let pitch = pitch::extract(&samples, SAMPLE_RATE);
            let mut result = crate::features::dsp::analyze(&audio, pitch.as_ref(), separate)?;
            if let Some(bass) = bass {
                result["bass"] =
                    serde_json::to_value(pitch::extract_bass(bass, SAMPLE_RATE)).map_err(|e| e.to_string())?;
                result["bassSource"] = Value::String("bass-stem".into());
            }
            self.feature_samples = Some((path.to_path_buf(), separate, samples, others));
            result
        };
        let mut errors = serde_json::Map::new();
        if !result["soundEmbeddings"].is_object() {
            result["soundEmbeddings"] = serde_json::json!({});
        }
        for name in models {
            let run = (|| -> Result<(), String> {
                let (pinned, _, _) = crate::features::sound::spec(name)?;
                if result["soundEmbeddings"][name]["model"] == pinned.model
                    && result["soundEmbeddings"][name]["vector"].is_array()
                {
                    return Ok(());
                }
                if !self.sound.contains_key(name) {
                    self.sound.insert(name.clone(), crate::features::sound::Sound::load(&self.folder, name)?);
                }
                result["soundEmbeddings"][name] = self.sound.get_mut(name).unwrap().measure(&audio)?;
                Ok(())
            })();
            if let Err(error) = run {
                errors.insert(name.clone(), Value::String(error));
            }
        }
        result["errors"] = Value::Object(errors);
        Ok(result)
    }
    fn lines(&mut self, job: &Job, separate: bool) -> Result<Vec<Line>, String> {
        Ok(self.align(job, separate)?.0)
    }

    fn align(&mut self, job: &Job, separate: bool) -> Result<(Vec<Line>, Option<Pitch>), String> {
        let (lines, pitch, _) = self.align_with_melody(job, separate, false)?;
        Ok((lines, pitch))
    }

    fn align_with_melody(&mut self, job: &Job, separate: bool, melody: bool) -> Result<run::Aligned, String> {
        let (lines, pitch, melody_key, _, _) = self.align_full(job, separate, melody)?;
        Ok((lines, pitch, melody_key))
    }

    fn align_full(&mut self, job: &Job, separate: bool, melody: bool) -> Result<run::AlignedFull, String> {
        let (samples, others) = match self.feature_samples.take() {
            Some((path, sep, samples, others)) if path == job.audio && sep == separate => (samples, others),
            _ => {
                if separate {
                    // Drums and bass come out of the same Demucs runs as the vocals, at no extra cost.
                    let audio = audio::load(&job.audio)?;
                    let mut stems = self.stems_from_audio(&audio, &["vocals", "drums", "bass"])?.into_iter();
                    let vocals = stems.next().unwrap_or_default();
                    (vocals, stems.next().zip(stems.next()))
                } else {
                    (self.mixed(&job.audio)?, None)
                }
            }
        };
        let bass = others.as_ref().and_then(|(_, b)| pitch::extract_range(b, SAMPLE_RATE, 35.0, 260.0));
        let rhythm: Option<Rhythm> = others.as_ref().and_then(|(d, _)| rhythm::extract(d, SAMPLE_RATE));
        let mut probs = self.characters()?.log_probs(&samples)?;
        let mut lines = self.time_frames(job, &probs)?;
        // A manual redo deliberately chose one source. Never switch it back.
        if separate && job.redo.is_none() && lines.iter().any(|line| line.flag.is_some()) {
            run::check_stop()?;
            // Reuse the original acoustic evidence elsewhere. CTC still sees the full
            // transcript, including nearby repeats, and only flagged lines can change.
            let retry = self.mixed(&job.audio).and_then(|mix| {
                let chars = self.characters()?;
                let step = chars.frame_seconds;
                let stride = (step * SAMPLE_RATE as f64).round() as usize;
                if stride == 0 {
                    return Err("Invalid model stride".into());
                }
                for range in retry_windows(&lines, &job.words.times, step, probs.frames) {
                    run::check_stop()?;
                    let start = (range.start * stride).min(mix.len());
                    let end = (range.end * stride).min(mix.len());
                    let patch = chars.log_probs(&mix[start..end])?;
                    if patch.frames == 0 {
                        continue;
                    }
                    if patch.vocabulary != probs.vocabulary {
                        return Err("Inconsistent vocabulary".into());
                    }
                    let at = range.start * probs.vocabulary;
                    let n = patch.frames.min(range.len()) * probs.vocabulary;
                    probs.values[at..at + n].copy_from_slice(&patch.values[..n]);
                }
                self.time_frames(job, &probs)
            });
            run::check_stop()?;
            match retry {
                Ok(mix) => {
                    let count = repair_lines(&mut lines, mix, &job.words.times);
                    eprintln!("Whole mix recovered {count} flagged lines");
                }
                Err(error) => eprintln!("Keeping vocal timing after whole-mix retry failed: {error}"),
            }
        }
        // Pitch after alignment, so the contour keeps only frames near the sung lines.
        let pitch = pitch::extract_for_lines(&samples, SAMPLE_RATE, Some(&lines), &pitch::PitchConfig::default());
        let melody_key = match (melody, pitch.as_ref()) {
            (true, Some(pitch)) => crate::melody::annotate_lines(&mut lines, pitch),
            _ => None,
        };
        Ok((lines, pitch, melody_key, bass, rhythm))
    }
}

/// Include context on both sides, including the supplied stamp for a drifting
/// line. Merge overlapping windows so a bad passage is inferred only once.
fn retry_windows(lines: &[Line], stamps: &[Option<f64>], step: f64, frames: usize) -> Vec<std::ops::Range<usize>> {
    let mut ranges = vec![];
    for (i, line) in lines.iter().enumerate().filter(|(_, l)| l.flag.is_some()) {
        let stamp = stamps.get(i).copied().flatten().filter(|t| t.is_finite()).unwrap_or(line.start);
        let start = (((line.start.min(stamp) - 1.5) / step).floor() as usize).min(frames);
        let end = (((line.end.max(stamp) + 1.5) / step).ceil() as usize).min(frames);
        if start < end {
            ranges.push(start..end);
        }
    }
    ranges.sort_by_key(|r| r.start);
    let mut merged: Vec<std::ops::Range<usize>> = vec![];
    for range in ranges {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    merged
}

/// Both passes use exactly the same transcript. Keep uncertain lines flagged for review.
fn repair_lines(lines: &mut [Line], mix: Vec<Line>, times: &[Option<f64>]) -> usize {
    let mut recovered = 0;
    for (i, candidate) in mix.into_iter().enumerate() {
        let original = &lines[i];
        if original.flag.is_none() || candidate.flag.is_some() || candidate.end <= candidate.start {
            continue;
        }
        let previous = lines[..i].iter().rev().find(|l| !l.syllables.is_empty());
        let next = lines[i + 1..].iter().find(|l| !l.syllables.is_empty());
        if previous.is_some_and(|l| l.end > candidate.start) || next.is_some_and(|l| l.start < candidate.end) {
            continue;
        }
        // A confident match to a different repetition is still a bad replacement.
        if let Some(Some(stamp)) = times.get(i)
            && (candidate.start - stamp).abs() > (original.start - stamp).abs() + align::OVERRUN_SECONDS
            && original.syllables.iter().any(|s| s.confidence > 0.0)
        {
            continue;
        }
        lines[i] = candidate;
        recovered += 1;
    }
    recovered
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::lyrics::Lyrics;
    use crate::timing::Recording;

    #[test]
    fn retries_only_affected_regions_and_merges_overlaps() {
        let weak = |t| crate::timing::syllable_line("A", &[], Some(t), Some(t + 1.), None);
        let mut lines = [weak(0.), weak(2.), weak(30.), weak(99.)];
        lines[2].flag = None;
        assert_eq!(retry_windows(&lines, &[None, None, None, Some(97.)], 0.02, 5000), [0..225, 4775..5000]);
        assert!(retry_windows(&lines[2..3], &[], 0.02, 5000).is_empty());
    }

    #[test]
    fn mix_repairs_only_clear_matches_between_neighbors() {
        let line = |start: f64, score: f64| {
            crate::timing::syllable_line(
                "A",
                &[crate::timing::CharTime { index: 0, start, end: start + 0.3, score }],
                None,
                None,
                None,
            )
        };
        let original = vec![line(0., 0.8), line(1., 0.1), line(2., 0.9)];
        for (start, score, accepted) in
            [(1.1, 0.9, true), (1., 0.2, false), (0.2, 0.9, false), (1.8, 0.9, false), (1.6, 0.9, false)]
        {
            let mut result = original.clone();
            let replacement = line(start, score);
            let mix = vec![line(0.1, 0.99), replacement.clone(), line(2.1, 0.99)];
            assert_eq!(repair_lines(&mut result, mix, &[None, Some(1.), None]), usize::from(accepted));
            assert_eq!(result[0], original[0]);
            assert_eq!(result[1], if accepted { replacement } else { original[1].clone() });
            assert_eq!(result[2], original[2]);
        }
    }

    #[test]
    fn reflect_padding_matches_numpy() {
        assert_eq!(reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2, 3), [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]);
        assert!(reflect_pad(&[], 0, 0).is_empty());
        assert_eq!(reflect_pad(&[], 2, 3), [0.0; 5]);
        assert_eq!(reflect_pad(&[7.0], 2, 1), [7.0, 7.0, 7.0, 7.0]);
    }

    #[test]
    fn pad1d_reflect_handles_empty_short_exact_and_asymmetric_pads() {
        assert!(pad1d_reflect(&[], 0, 0).is_empty());
        assert_eq!(pad1d_reflect(&[], 4, 0), [0.0; 4]);
        assert_eq!(pad1d_reflect(&[], 2, 3), [0.0; 5]);
        // len == 1 (< max_pad): zero-pads to length 4 first, then reflects.
        assert_eq!(pad1d_reflect(&[5.0], 3, 2), [0.0, 5.0, 0.0, 5.0, 0.0, 0.0]);
        // len < max_pad, right > left.
        assert_eq!(pad1d_reflect(&[1.0, 2.0], 1, 4), [2.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
        // len == max_pad, left > right.
        assert_eq!(pad1d_reflect(&[1.0, 2.0, 3.0], 3, 1), [0.0, 3.0, 2.0, 1.0, 2.0, 3.0, 0.0]);
        // len > max_pad falls straight through to reflect_pad.
        assert_eq!(pad1d_reflect(&[1.0, 2.0, 3.0, 4.0], 2, 3), reflect_pad(&[1.0, 2.0, 3.0, 4.0], 2, 3));
    }

    #[test]
    fn the_inverse_spectrogram_gives_the_signal_back() {
        let s = Spectrogram::new(64, 16);
        let x: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.07).sin() + 0.3 * ((i as f32) * 0.31).cos()).collect();
        let z = s.spec(&x);
        assert_eq!((z.len(), z[0].len()), (32, 1000usize.div_ceil(16)));
        let back = s.ispec(&z, x.len());
        // Demucs drops the two outer frames each side (its spectrogram branch fades in over the first hops; the
        // waveform branch covers them), so the round trip is exact only away from the ends.
        let error = x.iter().zip(&back).skip(64).take(1000 - 128).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(error < 1e-4, "{error}");
    }

    // Minimal proto3 encoder for synthetic ONNX ModelProto (IR v8, opset 17) fixtures with zero external deps.
    mod onnx_proto {
        #[derive(Clone, Copy)]
        pub enum Dim {
            Val(i64),
            Param(&'static str),
        }

        fn varint(mut v: u64, out: &mut Vec<u8>) {
            while v >= 0x80 {
                out.push((v as u8) | 0x80);
                v >>= 7;
            }
            out.push(v as u8);
        }

        fn field_varint(field: u32, v: u64, out: &mut Vec<u8>) {
            varint((field as u64) << 3, out);
            varint(v, out);
        }

        fn field_bytes(field: u32, bytes: &[u8], out: &mut Vec<u8>) {
            varint(((field as u64) << 3) | 2, out);
            varint(bytes.len() as u64, out);
            out.extend_from_slice(bytes);
        }

        fn field_str(field: u32, s: &str, out: &mut Vec<u8>) {
            field_bytes(field, s.as_bytes(), out);
        }

        pub fn value_info_f32(name: &str, dims: &[Dim]) -> Vec<u8> {
            let mut shape = Vec::new();
            for d in dims {
                let mut dim = Vec::new();
                match *d {
                    Dim::Val(n) => field_varint(1, n as u64, &mut dim),
                    Dim::Param(s) => field_str(2, s, &mut dim),
                }
                field_bytes(1, &dim, &mut shape);
            }
            let mut tensor_type = Vec::new();
            field_varint(1, 1, &mut tensor_type); // FLOAT = 1
            field_bytes(2, &shape, &mut tensor_type);
            let mut type_proto = Vec::new();
            field_bytes(1, &tensor_type, &mut type_proto);
            let mut vi = Vec::new();
            field_str(1, name, &mut vi);
            field_bytes(2, &type_proto, &mut vi);
            vi
        }

        pub fn tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
            let mut t = Vec::new();
            for &d in dims {
                field_varint(1, d as u64, &mut t);
            }
            field_varint(2, 1, &mut t); // FLOAT = 1
            field_str(8, name, &mut t);
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            field_bytes(9, &raw, &mut t);
            t
        }

        pub fn tensor_i64(name: &str, dims: &[i64], values: &[i64]) -> Vec<u8> {
            let mut t = Vec::new();
            for &d in dims {
                field_varint(1, d as u64, &mut t);
            }
            field_varint(2, 7, &mut t); // INT64 = 7
            field_str(8, name, &mut t);
            let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            field_bytes(9, &raw, &mut t);
            t
        }

        pub fn attr_ints(name: &str, ints: &[i64]) -> Vec<u8> {
            let mut a = Vec::new();
            field_str(1, name, &mut a);
            for &v in ints {
                field_varint(8, v as u64, &mut a);
            }
            field_varint(20, 7, &mut a); // INTS = 7
            a
        }

        pub fn node(op_type: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
            let mut n = Vec::new();
            for i in inputs {
                field_str(1, i, &mut n);
            }
            for o in outputs {
                field_str(2, o, &mut n);
            }
            field_str(4, op_type, &mut n);
            for a in attrs {
                field_bytes(5, a, &mut n);
            }
            n
        }

        pub fn model(inputs: &[Vec<u8>], outputs: &[Vec<u8>], initializers: &[Vec<u8>], nodes: &[Vec<u8>]) -> Vec<u8> {
            let mut g = Vec::new();
            for n in nodes {
                field_bytes(1, n, &mut g);
            }
            field_str(2, "synthetic", &mut g);
            for init in initializers {
                field_bytes(5, init, &mut g);
            }
            for i in inputs {
                field_bytes(11, i, &mut g);
            }
            for o in outputs {
                field_bytes(12, o, &mut g);
            }
            let mut opset = Vec::new();
            field_str(1, "", &mut opset);
            field_varint(2, 17, &mut opset);
            let mut m = Vec::new();
            field_varint(1, 8, &mut m); // IR v8
            field_bytes(7, &g, &mut m);
            field_bytes(8, &opset, &mut m);
            m
        }
    }

    fn write_synthetic_wav2vec2(folder: &Path) {
        use onnx_proto::*;
        // Vocabulary of 4: 0="<pad>", 1="|", 2="A", 3="B".
        // 1D Conv with kernel=320, stride=320 maps 16 kHz samples to 50 fps frames.
        // Filter 2 ("A") correlates with alternating +1/-1; bias 0 ("<pad>") wins on quiet/smooth audio.
        let mut weights = vec![0.0f32; 4 * 320];
        for k in 0..320 {
            weights[2 * 320 + k] = if k % 2 == 0 { 0.05 } else { -0.05 };
        }
        let bias = [2.0f32, -3.0, 0.0, -3.0];
        let bytes = model(
            &[value_info_f32("input_values", &[Dim::Val(1), Dim::Param("samples")])],
            &[value_info_f32("logits", &[Dim::Val(1), Dim::Param("frames"), Dim::Val(4)])],
            &[tensor_i64("axes", &[1], &[1]), tensor_f32("w", &[4, 1, 320], &weights), tensor_f32("b", &[4], &bias)],
            &[
                node("Unsqueeze", &["input_values", "axes"], &["u"], &[]),
                node("Conv", &["u", "w", "b"], &["conv"], &[attr_ints("strides", &[320])]),
                node("Transpose", &["conv"], &["logits"], &[attr_ints("perm", &[0, 2, 1])]),
            ],
        );
        std::fs::write(folder.join("wav2vec2.onnx"), bytes).unwrap();
        let meta = json!({
            "model": "synthetic-test",
            "vocabulary": {"<pad>": 0, "|": 1, "A": 2, "B": 3},
            "sample_rate": 16000,
            "frame_seconds": 0.02,
            "normalize": true,
        });
        std::fs::write(folder.join("wav2vec2.json"), meta.to_string()).unwrap();
    }

    fn write_synthetic_waveform_demucs(folder: &Path, segment_length: usize, sample_rate: u32) {
        use onnx_proto::*;
        let l = segment_length as i64;
        // Scales mix [1, 2, L] into stems [1, 4, 2, L] with weights [0.1, 0.2, 0.3, 1.0] (vocals = 1.0 * mix).
        let bytes = model(
            &[value_info_f32("mix", &[Dim::Val(1), Dim::Val(2), Dim::Val(l)])],
            &[value_info_f32("stems", &[Dim::Val(1), Dim::Val(4), Dim::Val(2), Dim::Val(l)])],
            &[tensor_i64("axes", &[1], &[1]), tensor_f32("scales", &[1, 4, 1, 1], &[0.1, 0.2, 0.3, 1.0])],
            &[node("Unsqueeze", &["mix", "axes"], &["u"], &[]), node("Mul", &["u", "scales"], &["stems"], &[])],
        );
        std::fs::write(folder.join("htdemucs.onnx"), bytes).unwrap();
        let meta = json!({
            "model": "synthetic-test",
            "graph": "waveform",
            "sample_rate": sample_rate,
            "segment_length": segment_length,
            "sources": ["drums", "bass", "other", "vocals"],
            "input": "mix",
            "output": "stems",
        });
        std::fs::write(folder.join("htdemucs.json"), meta.to_string()).unwrap();
    }

    fn write_synthetic_stft_demucs(folder: &Path, segment_length: usize, nfft: usize, hop: usize, sample_rate: u32) {
        use onnx_proto::*;
        let l = segment_length as i64;
        let freqs = (nfft / 2) as i64;
        let frames = segment_length.div_ceil(hop) as i64;
        // Passes mag [1, 4, F, T] straight into source 3 ("vocals") of spec [1, 4, 4, F, T], with wave = 0.
        let bytes = model(
            &[
                value_info_f32("mix", &[Dim::Val(1), Dim::Val(2), Dim::Val(l)]),
                value_info_f32("mag", &[Dim::Val(1), Dim::Val(4), Dim::Val(freqs), Dim::Val(frames)]),
            ],
            &[
                value_info_f32("spec", &[Dim::Val(1), Dim::Val(4), Dim::Val(4), Dim::Val(freqs), Dim::Val(frames)]),
                value_info_f32("wave", &[Dim::Val(1), Dim::Val(4), Dim::Val(2), Dim::Val(l)]),
            ],
            &[
                tensor_i64("axes", &[1], &[1]),
                tensor_f32("spec_scales", &[1, 4, 1, 1, 1], &[0.0, 0.0, 0.0, 1.0]),
                tensor_f32("wave_scales", &[1, 4, 1, 1], &[0.0, 0.0, 0.0, 0.0]),
            ],
            &[
                node("Unsqueeze", &["mag", "axes"], &["u_mag"], &[]),
                node("Mul", &["u_mag", "spec_scales"], &["spec"], &[]),
                node("Unsqueeze", &["mix", "axes"], &["u_mix"], &[]),
                node("Mul", &["u_mix", "wave_scales"], &["wave"], &[]),
            ],
        );
        std::fs::write(folder.join("htdemucs.onnx"), bytes).unwrap();
        let meta = json!({
            "model": "synthetic-test",
            "sample_rate": sample_rate,
            "segment_length": segment_length,
            "nfft": nfft,
            "hop": hop,
            "sources": ["drums", "bass", "other", "vocals"],
        });
        std::fs::write(folder.join("htdemucs.json"), meta.to_string()).unwrap();
    }

    #[test]
    fn synthetic_characters_log_probs_normalizes_chunks_and_drops_short_tail() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_wav2vec2(dir.path());
        let mut chars = Characters::load(dir.path(), "cpu").unwrap();
        assert_eq!(chars.token(' '), Some(1));
        assert_eq!(chars.token('a'), Some(2));
        assert_eq!(chars.token('B'), Some(3));
        assert_eq!(chars.token('9'), None);

        // Short inputs (< 0.1s = 1600 samples) are dropped cleanly.
        assert_eq!(chars.log_probs(&[]).unwrap().frames, 0);
        assert_eq!(chars.log_probs(&[0.25; 1599]).unwrap().frames, 0);

        // 30s chunk + 1000-sample (< 0.1s) tail: second chunk dropped -> 480_000 / 320 = 1500 frames.
        let step = CHUNK_SECONDS * SAMPLE_RATE as usize;
        let mut samples = vec![0.0f32; step + 1000];
        for (i, s) in samples.iter_mut().enumerate() {
            // Burst of alternating +1/-1 in frames 10..15 (samples 3200..4800), gentle ramp elsewhere.
            *s =
                if (3200..4800).contains(&i) { if i % 2 == 0 { 1.0 } else { -1.0 } } else { ((i % 97) as f32) * 0.001 };
        }
        let lp = chars.log_probs(&samples).unwrap();
        assert_eq!(lp.frames, 1500);
        assert_eq!(lp.vocabulary, 4);
        for f in 0..10 {
            let sum: f32 = (0..4).map(|t| lp.at(f, t).exp()).sum();
            assert!((sum - 1.0).abs() < 1e-5, "frame {f} sum {sum}");
            assert!(lp.at(f, 0) > lp.at(f, 2), "silent frame {f} should prefer <pad>");
        }
        for f in 10..15 {
            assert!(lp.at(f, 2) > lp.at(f, 0), "burst frame {f} should prefer 'A'");
        }

        // 30s chunk + 3200-sample (0.2s >= 0.1s) second chunk -> 1500 + 10 = 1510 frames.
        samples.resize(step + 3200, 0.1);
        assert_eq!(chars.log_probs(&samples).unwrap().frames, 1510);
    }

    #[test]
    fn synthetic_demucs_waveform_crossfades_overlapping_segments() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_waveform_demucs(dir.path(), 200, 44100);
        let mut demucs = Demucs::load(dir.path(), "cpu").unwrap();
        assert!(demucs.spectrogram.is_none());

        // 530 samples spans 4 overlapping 200-sample segments (stride = 150), exercising triangle crossfading.
        let left: Vec<f32> = (0..530).map(|i| ((i as f32) * 0.05).sin()).collect();
        let right: Vec<f32> = (0..530).map(|i| ((i as f32) * 0.09).cos()).collect();
        let mix = [left.clone(), right.clone()];

        let vocals = demucs.separate(&mix, "vocals").unwrap();
        for i in 0..530 {
            assert!((vocals[0][i] - left[i]).abs() < 1e-5, "L[{i}]: {} vs {}", vocals[0][i], left[i]);
            assert!((vocals[1][i] - right[i]).abs() < 1e-5, "R[{i}]: {} vs {}", vocals[1][i], right[i]);
        }

        let drums = demucs.separate(&mix, "drums").unwrap();
        for i in 0..530 {
            assert!((drums[0][i] - 0.1 * left[i]).abs() < 1e-5);
        }
        assert!(demucs.separate(&mix, "kazoo").is_err());
    }

    #[test]
    fn synthetic_demucs_spectrogram_round_trips_stft_and_istft_and_onnx_aligner_runs() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_stft_demucs(dir.path(), 512, 64, 16, 16000);
        write_synthetic_wav2vec2(dir.path());

        let mut demucs = Demucs::load(dir.path(), "cpu").unwrap();
        assert!(demucs.spectrogram.is_some());
        let left: Vec<f32> = (0..900).map(|i| ((i as f32) * 0.07).sin()).collect();
        let right: Vec<f32> = (0..900).map(|i| 0.5 * ((i as f32) * 0.11).cos()).collect();
        let vocals = demucs.separate(&[left.clone(), right.clone()], "vocals").unwrap();
        assert_eq!(vocals[0].len(), 900);
        // Away from the segment boundaries where the 2-hop outer spectrogram frames fade without a wave branch.
        for i in 80..350 {
            assert!((vocals[0][i] - left[i]).abs() < 1e-3, "L[{i}]: {} vs {}", vocals[0][i], left[i]);
            assert!((vocals[1][i] - right[i]).abs() < 1e-3, "R[{i}]: {} vs {}", vocals[1][i], right[i]);
        }

        // Write a 1-second 16 kHz mono WAV with an alternating +1/-1 burst ("A") and run OnnxAligner end to end.
        let wav_path = dir.path().join("song.wav");
        let pcm: Vec<i16> = (0..16000)
            .map(|i| {
                if (3200..5120).contains(&i) { if i % 2 == 0 { 20000 } else { -20000 } } else { ((i % 31) as i16) * 10 }
            })
            .collect();
        let data_len = (pcm.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&32000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in pcm {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&wav_path, wav).unwrap();

        let job = Job {
            recording: Recording::titled("Synthetic"),
            works: vec![],
            words: Lyrics::plain(vec!["A".into()], true, "venue-text"),
            target: dir.path().join("out.json"),
            audio: wav_path,
            separate: None,
            redo: None,
        };
        let mut aligner = OnnxAligner::new(Some(dir.path()), "cpu");
        let sep_lines = aligner.lines(&job, true).unwrap();
        let mix_lines = aligner.lines(&job, false).unwrap();
        assert_eq!(sep_lines.len(), 1);
        assert_eq!(mix_lines.len(), 1);
        assert_eq!(mix_lines[0].syllables.len(), 1);
        assert!((mix_lines[0].start - 0.2).abs() < 0.05, "start={}", mix_lines[0].start);
    }
}
