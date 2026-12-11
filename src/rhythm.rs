//! Tempo, beat, and measure extraction from the isolated Demucs drums stem.

use crate::timing::Rhythm;

const ENV_RATE: f64 = 100.0;
const MIN_BPM: f64 = 60.0;
const MAX_BPM: f64 = 180.0;

/// Extracts tempo (`bpm`), beat timestamps (`beats` in seconds), and `beats_per_bar` (3 or 4)
/// from the 16 kHz mono drums stem. Returns `None` if the stem is too short or has no percussive pulse.
pub fn extract(drums: &[f32], sample_rate: u32) -> Option<Rhythm> {
    if sample_rate == 0 || drums.is_empty() {
        return None;
    }
    let hop = ((sample_rate as f64 / ENV_RATE).round() as usize).max(1);
    let win = (hop * 2).min(drums.len());
    let mut rms = Vec::with_capacity(drums.len() / hop + 1);
    let mut i = 0;
    while i + win <= drums.len() {
        let slice = &drums[i..i + win];
        let e = (slice.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / slice.len() as f64).sqrt();
        rms.push(e);
        i += hop;
    }
    if rms.len() < 400 {
        return None;
    }

    // Half-wave rectified first difference: percussive onsets.
    let mut flux = vec![0.0f64; rms.len()];
    for t in 1..rms.len() {
        flux[t] = (rms[t] - rms[t - 1]).max(0.0);
    }
    let total_flux: f64 = flux.iter().sum();
    if total_flux < 1e-4 {
        return None;
    }

    // Autocorrelation over 60..=180 BPM.
    let lag_min = (ENV_RATE * 60.0 / MAX_BPM).floor() as usize;
    let lag_max = (ENV_RATE * 60.0 / MIN_BPM).ceil() as usize;
    if lag_max + 1 >= flux.len() {
        return None;
    }

    let mut scores = vec![0.0f64; lag_max + 1];
    let mut best_lag = lag_min;
    let mut best_score = -1.0f64;
    for lag in lag_min..=lag_max {
        let mut s = 0.0f64;
        for t in 0..(flux.len() - lag) {
            s += flux[t] * flux[t + lag];
        }
        scores[lag] = s;
        if s > best_score {
            best_score = s;
            best_lag = lag;
        }
    }
    if best_score <= 0.0 {
        return None;
    }

    // Parabolic refinement of the dominant beat period (in 10 ms frames).
    let period_frames = if best_lag > lag_min && best_lag < lag_max {
        let a = scores[best_lag - 1];
        let b = scores[best_lag];
        let c = scores[best_lag + 1];
        let denom = 2.0 * (a - 2.0 * b + c);
        if denom.abs() > 1e-12 {
            (best_lag as f64 + (a - c) / denom).clamp(lag_min as f64, lag_max as f64)
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };
    let period_sec = period_frames / ENV_RATE;
    let bpm = ((60.0 / period_sec) * 10.0).round() / 10.0;

    // Find best phase offset in [0, period_frames) by summing onset flux around each beat.
    let steps = (period_frames.ceil() as usize).max(1);
    let mut best_phase = 0.0f64;
    let mut best_phase_score = -1.0f64;
    for p in 0..steps {
        let phase = p as f64;
        let mut s = 0.0f64;
        let mut k = 0.0f64;
        while phase + k * period_frames < flux.len() as f64 {
            let idx = (phase + k * period_frames).round() as usize;
            let lo = idx.saturating_sub(1);
            let hi = (idx + 1).min(flux.len() - 1);
            let peak = flux[lo..=hi].iter().cloned().fold(0.0, f64::max);
            s += peak;
            k += 1.0;
        }
        if s > best_phase_score {
            best_phase_score = s;
            best_phase = phase;
        }
    }

    let duration_sec = drums.len() as f64 / sample_rate as f64;
    let mut beats = Vec::new();
    let mut t = best_phase / ENV_RATE;
    while t < duration_sec {
        beats.push((t * 1000.0).round() / 1000.0);
        t += period_sec;
    }
    if beats.len() < 4 {
        return None;
    }

    // Choose 4/4 vs 3/4 by comparing downbeat accent concentration across bar-phase offsets.
    let beat_energies: Vec<f64> = beats
        .iter()
        .map(|&bt| {
            let idx = (bt * ENV_RATE).round() as usize;
            let lo = idx.saturating_sub(2);
            let hi = (idx + 2).min(rms.len() - 1);
            rms[lo..=hi].iter().cloned().fold(0.0, f64::max)
        })
        .collect();
    let score_meter = |m: usize| -> f64 {
        (0..m)
            .map(|offset| {
                let mut sum = 0.0;
                let mut count = 0.0;
                for (bi, &e) in beat_energies.iter().enumerate() {
                    if bi % m == offset {
                        sum += e;
                        count += 1.0;
                    }
                }
                if count > 0.0 { sum / count } else { 0.0 }
            })
            .fold(0.0, f64::max)
    };
    let beats_per_bar = if score_meter(3) > score_meter(4) * 1.12 { 3 } else { 4 };

    Some(Rhythm { bpm, beats, beats_per_bar })
}
