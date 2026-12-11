//! Audio in: any file Symphonia reads (MP3, AAC/ALAC in M4A, FLAC, WAV, AIFF, Ogg Vorbis, CAF...), as planar
//! float channels, and torchaudio's resampler (Hann-windowed sinc, 6 zero crossings, 0.99 roll-off), so the models
//! hear what they heard in the Python tool.

#[cfg(feature = "models")]
use std::path::Path;

/// Channels x samples, and the sample rate.
pub struct Audio {
    pub channels: Vec<Vec<f32>>,
    pub rate: u32,
}

impl Audio {
    pub fn mono(&self) -> Vec<f32> {
        let n = self.channels.iter().map(Vec::len).min().unwrap_or(0);
        let count = self.channels.len().max(1) as f32;
        (0..n).map(|i| self.channels.iter().map(|c| c[i]).sum::<f32>() / count).collect()
    }
}

#[cfg(feature = "models")]
pub fn load(path: &Path) -> Result<Audio, String> {
    use symphonia::core::codecs::audio::AudioDecoderOptions;
    use symphonia::core::errors::Error;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, stream, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let track = format.default_track(TrackType::Audio).ok_or("no audio track")?;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).ok_or("no audio codec")?.clone();
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&params, &AudioDecoderOptions::default())
        .map_err(|e| e.to_string())?;
    let mut channels: Vec<Vec<f32>> = vec![];
    let mut rate = params.sample_rate.unwrap_or(0);
    let mut interleaved: Vec<f32> = vec![];
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        };
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(buffer) => {
                let count = buffer.spec().channels().count().max(1);
                rate = buffer.spec().rate();
                if channels.is_empty() {
                    channels = vec![vec![]; count];
                }
                interleaved.resize(buffer.samples_interleaved(), 0.0);
                buffer.copy_to_slice_interleaved(&mut interleaved);
                for frame in interleaved.chunks(count) {
                    for (c, s) in frame.iter().enumerate().take(channels.len()) {
                        channels[c].push(*s);
                    }
                }
            }
            Err(Error::DecodeError(_)) => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    if channels.is_empty() || rate == 0 {
        return Err(format!("{}: no audio", path.display()));
    }
    Ok(Audio { channels, rate })
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

struct SincKernel {
    orig: usize,
    new: usize,
    width: usize,
    taps: usize,
    /// Flat row-major `[phase * taps + k]` for contiguous cache access and auto-vectorization.
    weights: Vec<f32>,
}

fn sinc_kernel(from: u32, to: u32) -> std::sync::Arc<SincKernel> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    type KernelCache = Mutex<HashMap<(u32, u32), Arc<SincKernel>>>;
    static CACHE: OnceLock<KernelCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&(from, to)) {
        return Arc::clone(hit);
    }

    let g = gcd(from as u64, to as u64);
    let (orig, new) = ((from as u64 / g) as usize, (to as u64 / g) as usize);
    let zeros = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (zeros * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    let mut weights = vec![0f32; new * taps];
    for phase in 0..new {
        let row = &mut weights[phase * taps..(phase + 1) * taps];
        for (k, value) in row.iter_mut().enumerate() {
            let idx = (k as f64 - width as f64) / orig as f64;
            let mut t = (-(phase as f64) / new as f64 + idx) * base;
            t = t.clamp(-zeros, zeros);
            let window = (t * std::f64::consts::PI / zeros / 2.0).cos().powi(2);
            let t = t * std::f64::consts::PI;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            *value = (sinc * window * base / orig as f64) as f32;
        }
    }

    let kernel = Arc::new(SincKernel { orig, new, width, taps, weights });
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert((from, to), Arc::clone(&kernel));
    kernel
}

/// torchaudio.functional.resample with its defaults: `lowpass_filter_width=6`, `rolloff=0.99`,
/// `resampling_method="sinc_interp_hann"`.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == 0 || to == 0 || input.is_empty() {
        return Vec::new();
    }
    if from == to {
        return input.to_vec();
    }
    let k = sinc_kernel(from, to);
    let length = input.len();
    let mut padded = Vec::with_capacity(k.width + length + k.width + k.orig);
    padded.resize(k.width, 0f32);
    padded.extend_from_slice(input);
    padded.resize(padded.len() + k.width + k.orig, 0f32);
    let frames = (padded.len() - k.taps) / k.orig + 1;
    let target = (k.new * length).div_ceil(k.orig);
    let mut out = Vec::with_capacity(target);
    'outer: for j in 0..frames {
        let window = &padded[j * k.orig..j * k.orig + k.taps];
        for phase in 0..k.new {
            if out.len() == target {
                break 'outer;
            }
            let row = &k.weights[phase * k.taps..(phase + 1) * k.taps];
            out.push(window.iter().zip(row).map(|(x, w)| x * w).sum());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_a_tone_and_the_length() {
        let from = 44100;
        let tone: Vec<f32> =
            (0..from).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / from as f32).sin()).collect();
        let out = resample(&tone, from, 16000);
        assert_eq!(out.len(), 16000);
        // The same tone at the new rate, away from the edges.
        for (i, value) in out.iter().enumerate().take(15000).skip(1000) {
            let expected = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin();
            assert!((value - expected).abs() < 0.01, "{i}: {value} vs {expected}");
        }
    }

    #[test]
    fn resampling_handles_zero_rates_empty_identity_and_upsampling() {
        assert!(resample(&[1.0, -1.0], 0, 16000).is_empty());
        assert!(resample(&[1.0, -1.0], 44100, 0).is_empty());
        assert!(resample(&[1.0, -1.0], 0, 0).is_empty());
        assert!(resample(&[], 44100, 16000).is_empty());
        assert!(resample(&[], 16000, 16000).is_empty());
        assert_eq!(resample(&[0.25, -0.5, 0.75], 16000, 16000), [0.25, -0.5, 0.75]);

        let from = 16000;
        let to = 44100;
        let tone: Vec<f32> =
            (0..from).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / from as f32).sin()).collect();
        let up = resample(&tone, from, to);
        assert_eq!(up.len(), to as usize);
        for (i, value) in up.iter().enumerate().take(40000).skip(4000) {
            let expected = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / to as f32).sin();
            assert!((value - expected).abs() < 0.01, "{i}: {value} vs {expected}");
        }
    }

    #[test]
    fn mono_averages_channels_and_trims_uneven_lengths() {
        assert!(Audio { channels: vec![], rate: 16000 }.mono().is_empty());
        assert_eq!(Audio { channels: vec![vec![0.25, -0.5]], rate: 16000 }.mono(), [0.25, -0.5]);
        assert_eq!(Audio { channels: vec![vec![1.0, -1.0], vec![0.0, 0.5]], rate: 44100 }.mono(), [0.5, -0.25]);
        assert_eq!(
            Audio { channels: vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0], vec![7.0, 8.0]], rate: 48000 }
                .mono(),
            [4.0, 5.0]
        );
        assert_eq!(Audio { channels: vec![vec![1.0, 2.0, 99.0], vec![3.0, 4.0]], rate: 44100 }.mono(), [2.0, 3.0]);
    }

    #[cfg(feature = "models")]
    fn pcm16_wav(rate: u32, channels: &[&[i16]]) -> Vec<u8> {
        let ch_count = channels.len() as u16;
        let frames = channels.first().map_or(0, |c| c.len());
        let block_align = ch_count * 2;
        let byte_rate = rate * block_align as u32;
        let data_len = (frames * block_align as usize) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&ch_count.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..frames {
            for c in channels {
                out.extend_from_slice(&c[i].to_le_bytes());
            }
        }
        out
    }

    #[cfg(feature = "models")]
    #[test]
    fn load_decodes_mono_and_stereo_wav_and_rejects_empty_corrupt_or_missing_files() {
        let dir = tempfile::tempdir().unwrap();

        let mono_path = dir.path().join("mono.wav");
        std::fs::write(&mono_path, pcm16_wav(16000, &[&[0, 16384, -16384]])).unwrap();
        let mono = load(&mono_path).unwrap();
        assert_eq!(mono.rate, 16000);
        assert_eq!(mono.channels.len(), 1);
        for (got, want) in mono.channels[0].iter().zip([0.0f32, 0.5, -0.5]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }

        let stereo_path = dir.path().join("stereo.wav");
        std::fs::write(&stereo_path, pcm16_wav(44100, &[&[8192, -8192], &[-16384, 16384]])).unwrap();
        let stereo = load(&stereo_path).unwrap();
        assert_eq!(stereo.rate, 44100);
        assert_eq!(stereo.channels.len(), 2);
        for (got, want) in stereo.channels[0].iter().zip([0.25f32, -0.25]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }
        for (got, want) in stereo.channels[1].iter().zip([-0.5f32, 0.5]) {
            assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        }

        let empty_path = dir.path().join("empty.wav");
        std::fs::write(&empty_path, pcm16_wav(16000, &[&[]])).unwrap();
        let empty_err = load(&empty_path).err().unwrap();
        assert!(empty_err.contains("no audio"), "{empty_err}");

        let corrupt_path = dir.path().join("corrupt.wav");
        std::fs::write(&corrupt_path, b"not a valid audio container").unwrap();
        assert!(load(&corrupt_path).is_err());

        assert!(load(&dir.path().join("missing.wav")).is_err());
    }
}
