//! Spectral-flux onsets and tempo, EBU R128 loudness, spectral descriptors and YIN voice statistics.
use crate::{
    audio::{self, Audio},
    timing::Pitch,
};
use rustfft::{FftPlanner, num_complex::Complex};
use serde_json::{Value, json};

const RATE: u32 = 22050;
const WINDOW: usize = 1024;
const HOP: usize = 220;

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

pub fn analyze(audio: &Audio, pitch: Option<&Pitch>, separate: bool) -> Result<Value, String> {
    if audio.rate == 0
        || audio.channels.is_empty()
        || audio.channels[0].is_empty()
        || audio.channels.iter().any(|c| c.len() != audio.channels[0].len() || c.iter().any(|s| !s.is_finite()))
    {
        return Err("audio must have finite samples, equal channel lengths and a nonzero sample rate".into());
    }
    // Channel layouts beyond stereo are not inferred from channel count: that would mis-weight LFE/surround.
    if audio.channels.len() > 2 {
        return Err("native feature extraction currently supports mono or stereo audio".into());
    }
    let duration = audio.channels[0].len() as f64 / audio.rate as f64;
    let mut meter =
        ebur128::EbuR128::new(audio.channels.len() as u32, audio.rate, ebur128::Mode::I).map_err(|e| e.to_string())?;
    let channels: Vec<&[f32]> = audio.channels.iter().map(Vec::as_slice).collect();
    meter.add_frames_planar_f32(&channels).map_err(|e| e.to_string())?;
    let loudness = meter.loudness_global().ok().and_then(finite);
    let n = audio.channels.iter().map(Vec::len).sum::<usize>() as f64;
    let power = audio.channels.iter().flatten().map(|s| (*s as f64).powi(2)).sum::<f64>() / n;
    let peak = audio.channels.iter().flatten().map(|s| s.abs() as f64).fold(0.0, f64::max);
    let mono = audio::resample(&audio.mono(), audio.rate, RATE);
    let (envelope, sound) = spectrum(&mono);
    let rhythm = rhythm(&envelope, HOP as f64 / RATE as f64, duration);
    let bpm = rhythm["bpm"].as_f64();
    let onset_rate = rhythm["onsetRate"].as_f64().unwrap_or(0.0);
    let band = loudness.map(|l| {
        if l <= -16.0 || (bpm.is_some_and(|b| b < 92.0) && onset_rate < 2.5) {
            "ballad"
        } else if l >= -11.0 && (bpm.is_some_and(|b| b >= 108.0) || onset_rate >= 4.0) {
            "belter"
        } else {
            "mid"
        }
    });
    Ok(json!({"duration": duration, "rhythm": rhythm, "sound": sound,
        "energy": {"loudnessLufs": loudness, "rmsDbfs": finite(10.0 * power.log10()),
            "samplePeakDbfs": finite(20.0 * peak.log10()), "band": band},
        "voice": voice(pitch, separate), "pitch": pitch,
        "key": pitch.and_then(|p| crate::melody::detect_key(&p.frames, &[], 1.0 / p.rate))
    }))
}

fn voice(pitch: Option<&Pitch>, separate: bool) -> Value {
    let Some(pitch) = pitch else {
        return json!({"source": if separate {"vocal-stem"} else {"mix"}, "voicedFraction": 0.0});
    };
    let mut midi: Vec<f64> = pitch.frames.iter().flatten().copied().filter(|v| v.is_finite()).collect();
    midi.sort_by(f64::total_cmp);
    if midi.is_empty() {
        return Value::Null;
    }
    let median = midi[midi.len() / 2];
    let hz = 440.0 * 2f64.powf((median - 69.0) / 12.0);
    json!({"model": "yin/1", "source": if separate {"vocal-stem"} else {"mix"},
        "medianHz": hz, "medianMidi": median,
        "rangeSemitones": midi[(midi.len()-1)*9/10] - midi[(midi.len()-1)/10],
        "voicedFraction": midi.len() as f64 / pitch.frames.len().max(1) as f64,
        "register": if hz < 180.0 {"low"} else if hz < 300.0 {"mid"} else {"high"}})
}

/// Mean whole-track spectral measurements, not a learned semantic embedding.
fn spectrum(samples: &[f32]) -> (Vec<f64>, Value) {
    let fft = FftPlanner::<f64>::new().plan_fft_forward(WINDOW);
    let mut buffer = vec![Complex::default(); WINDOW];
    let mut previous = vec![0.0; WINDOW / 2 + 1];
    let mut envelope = Vec::new();
    let (mut centroid, mut bandwidth, mut rolloff, mut flatness, mut count) = (0.0, 0.0, 0.0, 0.0, 0);
    for start in (0..samples.len()).step_by(HOP) {
        for (i, b) in buffer.iter_mut().enumerate() {
            let window = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / WINDOW as f64).cos();
            *b = Complex::new(samples.get(start + i).copied().unwrap_or(0.0) as f64 * window, 0.0);
        }
        fft.process(&mut buffer);
        let magnitudes: Vec<f64> = buffer[..WINDOW / 2 + 1].iter().map(|v| v.norm()).collect();
        // Log magnitude reduces dominance by a few loud transients.
        let log: Vec<f64> = magnitudes.iter().map(|m| (1.0 + 10.0 * m).ln()).collect();
        envelope.push(log.iter().zip(&previous).map(|(a, b)| (a - b).max(0.0)).sum());
        previous = log;
        let sum: f64 = magnitudes.iter().sum();
        if sum > 1e-9 {
            let hz = |i: usize| i as f64 * RATE as f64 / WINDOW as f64;
            let c = magnitudes.iter().enumerate().map(|(i, m)| hz(i) * m).sum::<f64>() / sum;
            centroid += c;
            bandwidth +=
                (magnitudes.iter().enumerate().map(|(i, m)| (hz(i) - c).powi(2) * m).sum::<f64>() / sum).sqrt();
            let mut cumulative = 0.0;
            let index = magnitudes
                .iter()
                .position(|m| {
                    cumulative += m;
                    cumulative >= sum * 0.85
                })
                .unwrap_or(0);
            rolloff += hz(index);
            flatness += (magnitudes.iter().map(|m| m.max(1e-12).ln()).sum::<f64>() / magnitudes.len() as f64).exp()
                / (sum / magnitudes.len() as f64);
            count += 1;
        }
    }
    let zcr = samples.windows(2).filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative()).count() as f64
        / samples.len().saturating_sub(1).max(1) as f64;
    let avg = |v| (count > 0).then(|| v / count as f64);
    (
        envelope,
        json!({"model": "spectral-descriptors/1", "centroidHz": avg(centroid), "bandwidthHz": avg(bandwidth),
        "rolloff85Hz": avg(rolloff), "flatness": avg(flatness), "zeroCrossingRate": zcr}),
    )
}

/// Estimate a dominant periodic pulse from onset-strength autocorrelation (50–210 BPM), then choose
/// its phase from the onsets. Beat times are an estimated steady grid, not downbeats or a meter label.
pub fn rhythm(envelope: &[f64], hop: f64, duration: f64) -> Value {
    let mut peaks = Vec::new();
    for i in 1..envelope.len().saturating_sub(1) {
        let lo = i.saturating_sub(10);
        let hi = (i + 11).min(envelope.len());
        let mean = envelope[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
        if envelope[i] > mean * 1.5 + 1e-6
            && envelope[i] >= envelope[i - 1]
            && envelope[i] > envelope[i + 1]
            && peaks.last().is_none_or(|&p| (i - p) as f64 * hop >= 0.08)
        {
            peaks.push(i);
        }
    }
    // The STFT starts at each frame's time; its center is WINDOW/2 samples later.
    let offset = WINDOW as f64 / (2.0 * RATE as f64);
    let onsets: Vec<f64> = peaks.iter().map(|i| (*i as f64 * hop + offset).min(duration)).collect();
    let mut bpm = None;
    let mut confidence = 0.0;
    let mut beats = Vec::new();
    if peaks.len() >= 4 {
        let first = (60.0 / (210.0 * hop)).ceil() as usize;
        let last = ((60.0 / (50.0 * hop)).floor() as usize).min(envelope.len() / 2);
        let mut best = (0, 0.0);
        for lag in first..=last {
            let (mut cross, mut a, mut b) = (0.0, 0.0, 0.0);
            for i in lag..envelope.len() {
                cross += envelope[i] * envelope[i - lag];
                a += envelope[i] * envelope[i];
                b += envelope[i - lag] * envelope[i - lag];
            }
            let score = cross / (a * b).sqrt().max(1e-12);
            // Prefer the faster pulse when harmonic candidates are essentially tied.
            if score > best.1 + 0.015 {
                best = (lag, score);
            }
        }
        if best.0 > 0 && best.1 >= 0.15 {
            let mut period = best.0 as f64 * hop;
            // A regular onset train gives a more precise period than integer STFT lags and avoids
            // choosing half tempo merely because its lag happens to round closer to an integer.
            let mut intervals: Vec<f64> = onsets.windows(2).map(|w| w[1] - w[0]).collect();
            intervals.sort_by(f64::total_cmp);
            let median = intervals[intervals.len() / 2];
            if (60.0 / 210.0..=60.0 / 50.0).contains(&median)
                && intervals.iter().filter(|v| (**v - median).abs() < 0.03).count() * 4 >= intervals.len() * 3
            {
                period = (onsets.last().unwrap() - onsets[0]) / (onsets.len() - 1) as f64;
                best.0 = (period / hop).round() as usize;
            }
            bpm = Some(60.0 / period);
            confidence = best.1.clamp(0.0, 1.0);
            let phase = (0..best.0)
                .max_by(|&a, &b| {
                    let score = |p: usize| envelope.iter().skip(p).step_by(best.0).sum::<f64>();
                    score(a).total_cmp(&score(b))
                })
                .unwrap_or(0);
            let mut t = phase as f64 * hop + offset;
            while t < duration {
                beats.push(crate::timing::round3(t));
                t += period;
            }
        }
    }
    json!({"model": "spectral-flux-autocorrelation/1", "bpm": bpm, "confidence": confidence,
        "beats": beats, "beatTimes": beats, "beatsPerBar": null, "downbeats": [], "source": "mix", "beatMethod": "steady-grid", "onsetTimes": onsets,
        "onsetRate": if duration > 0.0 { peaks.len() as f64/duration } else {0.0}})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn silence_has_no_fabricated_tempo_pitch_or_loudness() {
        let doc = analyze(&Audio { channels: vec![vec![0.0; 44100]], rate: 44100 }, None, false).unwrap();
        assert!(doc["rhythm"]["bpm"].is_null());
        assert_eq!(doc["rhythm"]["beatTimes"], json!([]));
        assert!(doc["energy"]["loudnessLufs"].is_null());
        assert!(doc["pitch"].is_null());
    }
    #[test]
    fn a_click_track_has_the_expected_tempo_and_onsets() {
        for bpm in [60.0, 90.0, 120.0, 180.0] {
            let rate = 22050;
            let mut samples = vec![0.0; rate * 12];
            let mut beat = 0.5;
            while beat < 11.9 {
                let start = (beat * rate as f64) as usize;
                for j in 0..200 {
                    samples[start + j] = ((j as f64 * 1.23).sin() * (-(j as f64) / 30.0).exp()) as f32;
                }
                beat += 60.0 / bpm;
            }
            let doc = analyze(&Audio { channels: vec![samples], rate: rate as u32 }, None, false).unwrap();
            let measured = doc["rhythm"]["bpm"].as_f64().unwrap();
            assert!((measured - bpm).abs() < 3.0, "{bpm}: {measured}");
            let onset = doc["rhythm"]["onsetTimes"][0].as_f64().unwrap();
            assert!((onset - 0.5).abs() < 0.04, "{onset}");
        }
    }
    #[test]
    fn loudness_and_spectral_centroid_of_a_reference_tone() {
        let rate = 48000;
        let samples: Vec<f32> = (0..rate * 2)
            .map(|i| (0.1 * (std::f64::consts::TAU * 1000.0 * i as f64 / rate as f64).sin()) as f32)
            .collect();
        let doc = analyze(&Audio { channels: vec![samples], rate }, None, false).unwrap();
        assert!((doc["energy"]["loudnessLufs"].as_f64().unwrap() + 23.0).abs() < 0.2);
        assert!((doc["sound"]["centroidHz"].as_f64().unwrap() - 1000.0).abs() < 30.0);
    }
}
