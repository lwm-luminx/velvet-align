//! Vocal pitch contour extraction for sing-along melody lines.
//!
//! Extracts a monophonic fundamental frequency contour (in continuous MIDI semitones, so `midi % 12` is the chroma
//! pitch class and consecutive frames form a smooth melody line without octave wraparound) from the 16 kHz mono vocal
//! stem (or mixed audio when separation is off), at 20 frames per second (50 ms hop).

use crate::timing::Pitch;

/// Frame rate of the extracted pitch contour (frames per second).
pub const FRAME_RATE: f64 = 20.0;
const MIN_HZ: f64 = 75.0;
const MAX_HZ: f64 = 1050.0;
const YIN_THRESHOLD: f64 = 0.22;
const YIN_MAX_FALLBACK: f64 = 0.35;
const MIN_RMS: f64 = 0.006;

/// Extracts a vocal pitch contour in continuous MIDI semitones at [`FRAME_RATE`] Hz.
/// Returns `None` if the audio is too short or contains no voiced frames.
pub fn extract(samples: &[f32], sample_rate: u32) -> Option<Pitch> {
    extract_range(samples, sample_rate, MIN_HZ, MAX_HZ)
}

/// Bass guitar/synth range, including low B (30.87 Hz). Use an isolated bass stem.
pub fn extract_bass(samples: &[f32], sample_rate: u32) -> Option<Pitch> {
    extract_range(samples, sample_rate, 28.0, 450.0)
}

fn extract_range(samples: &[f32], sample_rate: u32, min_hz: f64, max_hz: f64) -> Option<Pitch> {
    if sample_rate == 0 || samples.is_empty() {
        return None;
    }
    let hop = ((sample_rate as f64 / FRAME_RATE).round() as usize).max(1);
    let window =
        ((sample_rate as f64 / min_hz * 3.0).ceil() as usize).max((sample_rate as usize) / 16).clamp(512, 8192);
    if samples.len() < window {
        return None;
    }

    let tau_min = ((sample_rate as f64 / max_hz).floor() as usize).max(2);
    let tau_max = ((sample_rate as f64 / min_hz).ceil() as usize).min(window / 2);
    if tau_max <= tau_min + 2 {
        return None;
    }

    let mut raw: Vec<Option<f64>> = Vec::with_capacity(samples.len() / hop + 1);
    let mut start = 0;
    while start + window <= samples.len() {
        let frame = &samples[start..start + window];
        raw.push(frame_midi(frame, sample_rate, tau_min, tau_max, min_hz, max_hz));
        start += hop;
    }

    let smoothed = smooth_octaves(&raw);
    if smoothed.iter().all(Option::is_none) {
        return None;
    }
    let frames = smoothed.into_iter().map(|v| v.map(|m| (m * 100.0).round() / 100.0)).collect();
    Some(Pitch { rate: FRAME_RATE, frames })
}

/// Estimates continuous MIDI pitch for a single frame using YIN cumulative mean normalized difference.
fn frame_midi(
    frame: &[f32],
    sample_rate: u32,
    tau_min: usize,
    tau_max: usize,
    min_hz: f64,
    max_hz: f64,
) -> Option<f64> {
    let mean_sq = frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / frame.len() as f64;
    if mean_sq.sqrt() < MIN_RMS {
        return None;
    }

    let half = frame.len() - tau_max;
    if half < tau_max {
        return None;
    }

    let mut cmnd = vec![1.0f64; tau_max + 1];
    let mut running_sum = 0.0f64;
    for tau in 1..=tau_max {
        let mut diff = 0.0f64;
        for j in 0..half {
            let d = frame[j] as f64 - frame[j + tau] as f64;
            diff += d * d;
        }
        running_sum += diff;
        cmnd[tau] = if running_sum > 1e-12 { diff * (tau as f64) / running_sum } else { 1.0 };
    }

    let mut best_tau = None;
    let mut tau = tau_min;
    while tau < tau_max {
        if cmnd[tau] < YIN_THRESHOLD {
            while tau + 1 < tau_max && cmnd[tau + 1] < cmnd[tau] {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    let tau = match best_tau {
        Some(t) => t,
        None => {
            let (t, &val) = cmnd[tau_min..tau_max]
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))?;
            if val > YIN_MAX_FALLBACK {
                return None;
            }
            tau_min + t
        }
    };

    // Parabolic interpolation around `tau` for sub-sample accuracy.
    let refined = if tau > tau_min && tau + 1 < tau_max {
        let a = cmnd[tau - 1];
        let b = cmnd[tau];
        let c = cmnd[tau + 1];
        let denom = 2.0 * (a - 2.0 * b + c);
        if denom.abs() > 1e-12 { tau as f64 + (a - c) / denom } else { tau as f64 }
    } else {
        tau as f64
    };

    let hz = sample_rate as f64 / refined;
    if !(min_hz..=max_hz).contains(&hz) {
        return None;
    }
    Some(69.0 + 12.0 * (hz / 440.0).log2())
}

/// Suppresses isolated single-frame spikes and octave jumps using a 3-frame median on voiced neighbours.
fn smooth_octaves(frames: &[Option<f64>]) -> Vec<Option<f64>> {
    frames
        .iter()
        .enumerate()
        .map(|(i, &cur)| {
            let cur = cur?;
            let prev = i.checked_sub(1).and_then(|j| frames[j]);
            let next = frames.get(i + 1).copied().flatten();
            match (prev, next) {
                (Some(p), Some(n)) => {
                    let mut trio = [p, cur, n];
                    trio.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    Some(trio[1])
                }
                _ => Some(cur),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn sine_wave(hz: f64, seconds: f64, rate: u32) -> Vec<f32> {
        let count = (seconds * rate as f64) as usize;
        (0..count)
            .map(|i| {
                let t = i as f64 / rate as f64;
                (0.4 * (TAU * hz * t).sin() + 0.15 * (TAU * 2.0 * hz * t).sin()) as f32
            })
            .collect()
    }

    #[test]
    fn bass_range_includes_low_b_and_preserves_silence() {
        for (hz, midi) in [(30.8677, 23.0), (41.2034, 28.0), (110.0, 45.0)] {
            let pitch = extract_bass(&sine_wave(hz, 0.5, 16_000), 16_000).unwrap();
            let voiced: Vec<_> = pitch.frames.iter().flatten().copied().collect();
            assert!(!voiced.is_empty());
            assert!(voiced.iter().all(|v| (v - midi).abs() < 0.2), "{hz}: {voiced:?}");
        }
        assert!(extract_bass(&vec![0.0; 16_000], 16_000).is_none());
    }

    #[test]
    fn extracts_midi_and_chroma_for_pure_tones() {
        // A4 = 440 Hz -> MIDI 69.0 (chroma 9)
        let a4 = sine_wave(440.0, 0.5, 16_000);
        let pitch = extract(&a4, 16_000).expect("should detect A4");
        assert_eq!(pitch.rate, 20.0);
        let voiced: Vec<f64> = pitch.frames.iter().filter_map(|&v| v).collect();
        assert!(!voiced.is_empty());
        for m in voiced {
            assert!((m - 69.0).abs() < 0.15, "expected ~69.0, got {m}");
        }

        // C4 = 261.6256 Hz -> MIDI 60.0 (chroma 0)
        let c4 = sine_wave(261.6256, 0.5, 16_000);
        let pitch = extract(&c4, 16_000).expect("should detect C4");
        let voiced: Vec<f64> = pitch.frames.iter().filter_map(|&v| v).collect();
        assert!(!voiced.is_empty());
        for m in voiced {
            assert!((m - 60.0).abs() < 0.15, "expected ~60.0, got {m}");
        }
    }

    #[test]
    fn silence_returns_none() {
        let silence = vec![0.0f32; 16_000];
        assert!(extract(&silence, 16_000).is_none());
    }
}
