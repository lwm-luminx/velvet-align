//! Model-specific preprocessing, implemented in Rust and checked against the reference PyTorch pipelines.
use rustfft::{FftPlanner, num_complex::Complex32};

/// BEATs' Kaldi fbank: 16 kHz, 25 ms Povey window, 10 ms hop, DC removal, preemphasis,
/// 128 mel bands (20 Hz–Nyquist), natural log, and the published training normalization.
pub fn beats(samples: &[f32]) -> Vec<f32> {
    let nfft = 512;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(nfft);
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let lo = mel(20.0);
    let step = (mel(8000.0) - lo) / 129.0;
    let filters: Vec<Vec<(usize, f32)>> = (0..128)
        .map(|b| {
            let (l, c, r) = (lo + b as f32 * step, lo + (b + 1) as f32 * step, lo + (b + 2) as f32 * step);
            (0..256)
                .filter_map(|i| {
                    let x = mel(i as f32 * 16000.0 / nfft as f32);
                    let weight = ((x - l) / (c - l)).min((r - x) / (r - c)).max(0.0);
                    (weight > 0.0).then_some((i, weight))
                })
                .collect()
        })
        .collect();
    let window: Vec<f32> =
        (0..400).map(|i| (0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / 399.0).cos()).powf(0.85)).collect();
    let mut output = Vec::new();
    let mut buffer = vec![Complex32::default(); nfft];
    for frame in samples.windows(400).step_by(160) {
        let mean = frame.iter().sum::<f32>() / 400.0;
        for i in 0..400 {
            let current = (frame[i] - mean) * 32768.0;
            let previous = (frame[i.saturating_sub(1)] - mean) * 32768.0;
            buffer[i] = Complex32::new((current - 0.97 * previous) * window[i], 0.0);
        }
        buffer[400..].fill(Complex32::default());
        fft.process(&mut buffer);
        for filter in &filters {
            let power = filter.iter().map(|(i, w)| buffer[*i].norm_sqr() * w).sum::<f32>();
            output.push((power.max(f32::EPSILON).ln() - 15.41663) / (2.0 * 6.55582));
        }
    }
    output
}

/// MusicFM MSD: torchaudio's centered reflect-padded periodic Hann STFT, HTK mel filters,
/// dB power (no top-dB clipping), training mean/std, and the last time frame discarded.
pub fn musicfm(samples: &[f32]) -> Vec<f32> {
    let nfft = 2048;
    let frames = samples.len() / 240; // centered STFT has one extra frame; the reference removes it
    let fft = FftPlanner::<f32>::new().plan_fft_forward(nfft);
    #[derive(serde::Deserialize)]
    struct Config {
        window: Vec<f32>,
        filters: Vec<Vec<(usize, f32)>>,
    }
    static CONFIG: std::sync::OnceLock<Config> = std::sync::OnceLock::new();
    // These rounded buffers are part of the published checkpoint, not regenerated mathematical filters.
    let config = CONFIG.get_or_init(|| {
        serde_json::from_str(include_str!("musicfm_frontend.json")).expect("bundled MusicFM coefficients")
    });
    let (window, filters) = (&config.window, &config.filters);
    let mut output = vec![0.0; frames * 128];
    let mut buffer = vec![Complex32::default(); nfft];
    for frame in 0..frames {
        for i in 0..nfft {
            let mut index = frame as isize * 240 + i as isize - 1024;
            if samples.len() > 1 {
                while index < 0 || index >= samples.len() as isize {
                    index = if index < 0 { -index } else { 2 * samples.len() as isize - 2 - index };
                }
            } else {
                index = 0;
            }
            buffer[i] = Complex32::new(samples.get(index as usize).copied().unwrap_or(0.0) * window[i], 0.0);
        }
        fft.process(&mut buffer);
        for (band, filter) in filters.iter().enumerate() {
            let power = filter.iter().map(|(i, w)| buffer[*i].norm_sqr() * w).sum::<f32>();
            let db = 10.0 * power.max(1e-10).log10();
            if frame < frames {
                output[band * frames + frame] = db;
            }
        }
    }
    for value in &mut output {
        *value = (*value - 6.768445) / 18.417923;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    fn floats(path: &std::path::Path) -> Vec<f32> {
        std::fs::read(path).unwrap().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
    }
    #[test]
    #[ignore = "requires reference arrays from the one-time model export"]
    fn native_frontends_match_pytorch() {
        let folder = std::path::PathBuf::from(std::env::var("VELVET_CLAP_TEST_MODELS").unwrap());
        for (name, extract) in [("beats", beats as fn(&[f32]) -> Vec<f32>), ("musicfm", musicfm)] {
            let wave = floats(&folder.join(format!("{name}-reference-wave.f32")));
            let expected = floats(&folder.join(format!("{name}-reference-input.f32")));
            let actual = extract(&wave);
            assert_eq!(actual.len(), expected.len());
            let rms =
                (actual.iter().zip(&expected).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / actual.len() as f32).sqrt();
            let max = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("{name}: frontend RMS {rms}, max {max}");
            assert!(rms < 0.005, "{name}: {rms}");
        }
    }
}
