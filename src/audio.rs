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
        let n = self.channels.first().map_or(0, Vec::len);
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

/// torchaudio.functional.resample with its defaults: `lowpass_filter_width=6`, `rolloff=0.99`,
/// `resampling_method="sinc_interp_hann"`.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() {
        return input.to_vec();
    }
    let g = gcd(from as u64, to as u64);
    let (orig, new) = ((from as u64 / g) as usize, (to as u64 / g) as usize);
    let zeros = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (zeros * orig as f64 / base).ceil() as usize;
    let taps = 2 * width + orig;
    // kernel[phase][k]: torchaudio's _get_sinc_resample_kernel.
    let mut kernel = vec![vec![0f32; taps]; new];
    for (phase, row) in kernel.iter_mut().enumerate() {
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
    let length = input.len();
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(input);
    padded.extend(std::iter::repeat_n(0f32, width + orig));
    let frames = (padded.len() - taps) / orig + 1;
    let target = (new * length).div_ceil(orig);
    let mut out = Vec::with_capacity(frames * new);
    'outer: for j in 0..frames {
        let window = &padded[j * orig..j * orig + taps];
        for row in &kernel {
            if out.len() == target {
                break 'outer;
            }
            out.push(window.iter().zip(row).map(|(x, k)| x * k).sum());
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
}
