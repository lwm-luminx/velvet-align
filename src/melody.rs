//! Experimental vocal pitch tracking (YIN), key detection (Krumhansl–Schmuckler), and Key of C transposition
//! per forced-aligned syllable.
//!
//! Runs on the 16 kHz mono vocal stem (or mix when separation is off) that [`crate::models::OnnxAligner`] already
//! decodes, using the syllable `[start, end]` windows from [`crate::timing::syllable_line`].

use crate::timing::{Line, MelodyKey};

/// Frame window for YIN at 16 kHz (64 ms, covers down to ~65 Hz / C2).
const WINDOW_SAMPLES: usize = 1024;
/// YIN cumulative mean normalized difference threshold for voiced frames.
const YIN_THRESHOLD: f64 = 0.15;
/// Vocal fundamental frequency bounds in Hz (~D2 to ~C#6).
const MIN_HZ: f64 = 75.0;
const MAX_HZ: f64 = 1100.0;
/// Minimum RMS energy for a frame to be considered voiced.
const MIN_RMS: f64 = 0.008;

const PITCH_NAMES: [&str; 12] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const KEY_NAMES: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

/// Krumhansl–Schmuckler major & minor key profiles (pitch classes C..B).
const MAJOR_PROFILE: [f64; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE: [f64; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

/// Converts frequency in Hz to fractional MIDI note number (A4 = 440 Hz -> 69.0).
pub fn hz_to_midi(hz: f64) -> f64 {
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// Formats an integer MIDI note (0..=127) as e.g. `"C4"`, `"G4"`.
pub fn midi_to_note(midi: u8) -> String {
    let pc = (midi % 12) as usize;
    let octave = (midi as i32 / 12) - 1;
    format!("{}{}", PITCH_NAMES[pc], octave)
}

/// Estimates per-frame F0 (as fractional MIDI) on `samples` at `sample_rate`, hopping every `frame_seconds`.
pub fn f0_frames(samples: &[f32], sample_rate: u32, frame_seconds: f64) -> Vec<Option<f64>> {
    if samples.len() < WINDOW_SAMPLES || sample_rate == 0 || frame_seconds <= 0.0 {
        return vec![];
    }
    let hop = ((sample_rate as f64 * frame_seconds).round() as usize).max(1);
    let tau_min = ((sample_rate as f64 / MAX_HZ).floor() as usize).max(2);
    let tau_max = ((sample_rate as f64 / MIN_HZ).ceil() as usize).min(WINDOW_SAMPLES / 2);
    if tau_max <= tau_min + 2 {
        return vec![];
    }

    let mut out = Vec::with_capacity(samples.len() / hop + 1);
    let mut diff = vec![0.0f64; tau_max + 1];
    let mut cmndf = vec![0.0f64; tau_max + 1];

    let mut pos = 0usize;
    while pos + WINDOW_SAMPLES <= samples.len() {
        let frame = &samples[pos..pos + WINDOW_SAMPLES];
        let rms = (frame.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / WINDOW_SAMPLES as f64).sqrt();
        if rms < MIN_RMS {
            out.push(None);
            pos += hop;
            continue;
        }

        // YIN difference function d(tau)
        let half = WINDOW_SAMPLES - tau_max;
        for tau in 1..=tau_max {
            let mut sum = 0.0f64;
            for j in 0..half {
                let d = frame[j] as f64 - frame[j + tau] as f64;
                sum += d * d;
            }
            diff[tau] = sum;
        }

        // Cumulative mean normalized difference function
        cmndf[0] = 1.0;
        let mut running = 0.0f64;
        for tau in 1..=tau_max {
            running += diff[tau];
            cmndf[tau] = if running > 0.0 { diff[tau] * tau as f64 / running } else { 1.0 };
        }

        // First dip below YIN_THRESHOLD, then local minimum
        let mut best_tau = None;
        let mut tau = tau_min;
        while tau <= tau_max {
            if cmndf[tau] < YIN_THRESHOLD {
                while tau < tau_max && cmndf[tau + 1] < cmndf[tau] {
                    tau += 1;
                }
                best_tau = Some(tau);
                break;
            }
            tau += 1;
        }

        let midi = best_tau.and_then(|t| {
            // Parabolic interpolation around t for sub-sample precision
            let refined = if t > tau_min && t < tau_max {
                let s0 = cmndf[t - 1];
                let s1 = cmndf[t];
                let s2 = cmndf[t + 1];
                let denom = 2.0 * (2.0 * s1 - s2 - s0);
                if denom.abs() > 1e-12 { t as f64 + (s2 - s0) / denom } else { t as f64 }
            } else {
                t as f64
            };
            let hz = sample_rate as f64 / refined;
            if (MIN_HZ..=MAX_HZ).contains(&hz) { Some(hz_to_midi(hz)) } else { None }
        });
        out.push(midi);
        pos += hop;
    }
    out
}

fn pearson(a: &[f64; 12], b: &[f64; 12], shift: usize) -> f64 {
    let mean_a = a.iter().sum::<f64>() / 12.0;
    let mean_b = b.iter().sum::<f64>() / 12.0;
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for i in 0..12 {
        let da = a[(i + shift) % 12] - mean_a;
        let db = b[i] - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom > 0.0 { num / denom } else { 0.0 }
}

/// Detects the song's key from voiced F0 frames inside the lyric lines and returns the semitone shift to Key of C
/// (C major / relative A minor), normalized to `[-5, 6]`.
pub fn detect_key(frames: &[Option<f64>], lines: &[Line], frame_seconds: f64) -> Option<MelodyKey> {
    if frames.is_empty() || frame_seconds <= 0.0 {
        return None;
    }
    let mut hist = [0.0f64; 12];
    let mut total = 0.0f64;

    // Prefer frames inside timed syllables so instrumental intros/outros don't bias the vocal key.
    for line in lines {
        for syl in &line.syllables {
            let first = (syl.start / frame_seconds).floor().max(0.0) as usize;
            let last = (syl.end / frame_seconds).ceil().max(0.0) as usize;
            for i in first..=last.min(frames.len().saturating_sub(1)) {
                if let Some(midi) = frames.get(i).copied().flatten() {
                    let pc = (midi.round() as i32).rem_euclid(12) as usize;
                    hist[pc] += 1.0;
                    total += 1.0;
                }
            }
        }
    }
    if total < 10.0 {
        hist = [0.0; 12];
        total = 0.0;
        for midi in frames.iter().copied().flatten() {
            let pc = (midi.round() as i32).rem_euclid(12) as usize;
            hist[pc] += 1.0;
            total += 1.0;
        }
    }
    if total < 3.0 {
        return None;
    }

    let mut best_score = f64::NEG_INFINITY;
    let mut best_tonic = 0usize;
    let mut best_minor = false;

    for tonic in 0..12 {
        let maj = pearson(&hist, &MAJOR_PROFILE, tonic);
        if maj > best_score {
            best_score = maj;
            best_tonic = tonic;
            best_minor = false;
        }
        let min = pearson(&hist, &MINOR_PROFILE, tonic);
        if min > best_score {
            best_score = min;
            best_tonic = tonic;
            best_minor = true;
        }
    }

    // Relative major tonic (minor tonic + 3 semitones) maps to C (0).
    let major_tonic = if best_minor { (best_tonic + 3) % 12 } else { best_tonic };
    let mut shift = -(major_tonic as i32);
    if shift <= -6 {
        shift += 12;
    } else if shift > 6 {
        shift -= 12;
    }

    let detected_key = format!("{} {}", KEY_NAMES[best_tonic], if best_minor { "minor" } else { "major" });
    Some(MelodyKey { detected_key, transpose_semitones: shift, target_key: "C major".to_string() })
}

/// Annotates each syllable in `lines` with its Key of C `note` and `midi` pitch from `samples`.
pub fn annotate_lines(lines: &mut [Line], samples: &[f32], sample_rate: u32, frame_seconds: f64) -> Option<MelodyKey> {
    let frames = f0_frames(samples, sample_rate, frame_seconds);
    let key = detect_key(&frames, lines, frame_seconds)?;
    let shift = key.transpose_semitones as f64;

    for line in lines.iter_mut() {
        for syl in line.syllables.iter_mut() {
            let first = (syl.start / frame_seconds).floor().max(0.0) as usize;
            let last = (syl.end / frame_seconds).ceil().max(0.0) as usize;
            let mut pitches: Vec<f64> =
                (first..=last.min(frames.len().saturating_sub(1))).filter_map(|i| frames[i]).collect();
            if pitches.is_empty() {
                continue;
            }
            pitches.sort_by(f64::total_cmp);
            let median = pitches[pitches.len() / 2];
            syl.original_midi = Some(median);
            syl.original_note = Some(midi_to_note(median.round().clamp(0.0, 127.0) as u8));
            let transposed = (median + shift).round().clamp(0.0, 127.0) as u8;
            syl.midi = Some(transposed);
            syl.note = Some(midi_to_note(transposed));
        }
    }
    Some(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::Syllable;

    fn synth_notes(notes_hz_dur: &[(f64, f64)], sample_rate: u32) -> Vec<f32> {
        let mut out = vec![];
        for &(hz, dur) in notes_hz_dur {
            let n = (sample_rate as f64 * dur).round() as usize;
            for i in 0..n {
                let t = i as f64 / sample_rate as f64;
                // Fundamental + mild 2nd harmonic, like a sung vowel
                let v = if hz > 0.0 {
                    0.5 * (2.0 * std::f64::consts::PI * hz * t).sin()
                        + 0.2 * (2.0 * std::f64::consts::PI * hz * 2.0 * t).sin()
                } else {
                    0.0
                };
                out.push(v as f32);
            }
        }
        out
    }

    fn midi_hz(midi: i32) -> f64 {
        440.0 * 2.0f64.powf((midi - 69) as f64 / 12.0)
    }

    #[test]
    fn yin_tracks_a4_and_c5() {
        let sr = 16000;
        let samples = synth_notes(&[(440.0, 0.3), (523.25, 0.3)], sr);
        let frames = f0_frames(&samples, sr, 0.02);
        let first_half: Vec<f64> = frames[2..12].iter().filter_map(|&x| x).collect();
        let second_half: Vec<f64> = frames[17..26].iter().filter_map(|&x| x).collect();
        assert!(!first_half.is_empty());
        assert!(!second_half.is_empty());
        assert!((first_half[first_half.len() / 2] - 69.0).abs() < 0.25);
        assert!((second_half[second_half.len() / 2] - 72.0).abs() < 0.25);
    }

    #[test]
    fn transposes_b_major_melody_to_key_of_c() {
        // B major melody (includes E4 = 64 to disambiguate B major from F# major):
        // Phrase 1: D#4 (63), F#4 (66), G#4 (68), F#4 (66) -> Key of C: E4, G4, A4, G4
        // Phrase 2: F#4 (66), G#4 (68), F#4 (66), E4 (64), D#4 (63), C#4 (61), B3 (59) -> G4, A4, G4, F4, E4, D4, C4
        let sr = 16000;
        let seq = [
            (63, 0.35),
            (66, 0.35),
            (68, 0.35),
            (66, 0.65),
            (66, 0.35),
            (68, 0.35),
            (66, 0.35),
            (64, 0.40),
            (63, 0.35),
            (61, 0.35),
            (59, 0.65),
        ];
        let audio_spec: Vec<(f64, f64)> = seq.iter().map(|&(m, d)| (midi_hz(m), d)).collect();
        let samples = synth_notes(&audio_spec, sr);

        let mut t = 0.0;
        let syllables: Vec<Syllable> = seq
            .iter()
            .map(|&(_, d)| {
                let s = Syllable {
                    length: 2,
                    start: t,
                    end: t + d,
                    confidence: 0.9,
                    note: None,
                    midi: None,
                    original_midi: None,
                    original_note: None,
                };
                t += d;
                s
            })
            .collect();
        let mut lines = vec![Line { digest: "d".into(), start: 0.0, end: t, syllables, flag: None }];

        let key = annotate_lines(&mut lines, &samples, sr, 0.02).expect("detected key");
        assert_eq!(key.transpose_semitones, 1);
        assert_eq!(key.target_key, "C major");
        for syllable in &lines[0].syllables {
            let original = syllable.original_midi.unwrap();
            assert_eq!(syllable.midi.unwrap(), (original + 1.0).round() as u8);
            assert_eq!(syllable.original_note.as_deref(), Some(midi_to_note(original.round() as u8).as_str()));
        }
        let json = serde_json::to_value(&lines).unwrap();
        assert!(json[0]["syllables"][0]["originalMidi"].is_number());
        let restored: Vec<Line> = serde_json::from_value(json).unwrap();
        assert_eq!(restored, lines);
        let notes: Vec<_> = lines[0].syllables.iter().map(|s| s.note.as_deref().unwrap()).collect();
        assert_eq!(notes, vec!["E4", "G4", "A4", "G4", "G4", "A4", "G4", "F4", "E4", "D4", "C4"]);
    }
}
