//! Vocal pitch contour extraction for sing-along melody lines.
//!
//! Extracts a monophonic fundamental frequency contour (in continuous MIDI semitones, so `midi % 12` is the chroma
//! pitch class and consecutive frames form a smooth melody line without octave wraparound) from the 16 kHz mono vocal
//! stem (or mixed audio when separation is off), at 20 frames per second (50 ms hop).
//!
//! Raw YIN frames are then cleaned ([`clean`]) so the contour only holds sung notes: frames far quieter than the
//! song's own vocal level (separation bleed in instrumental breaks) are dropped, a run of frames must reach a clear
//! periodicity somewhere to count, frames outside the lyric lines are dropped when line timing is known, short gaps
//! inside a phrase are bridged, a median removes spikes, and runs shorter than [`PitchConfig::min_run_frames`] go.

use crate::timing::{Line, Pitch};

/// Frame rate of the extracted pitch contour (frames per second).
pub const FRAME_RATE: f64 = 20.0;
const MIN_HZ: f64 = 100.0;
const MAX_HZ: f64 = 1050.0;
const YIN_THRESHOLD: f64 = 0.22;
const YIN_MAX_FALLBACK: f64 = 0.35;
const MIN_RMS: f64 = 0.006;

/// How the raw contour is cleaned. The defaults are the measured starting point; see `docs/AUDIO_RESEARCH.md`.
#[derive(Clone, Debug, PartialEq)]
pub struct PitchConfig {
    /// Frames quieter than the song's 90th percentile voiced RMS by more than this many dB are unvoiced.
    pub relative_floor_db: f64,
    /// Absolute RMS floor (full scale 1.0).
    pub min_rms: f64,
    /// A run of voiced frames counts only if at least one frame is this periodic (YIN aperiodicity, lower is
    /// clearer).
    pub start_aperiodicity: f64,
    /// Frames this periodic or better may continue a run.
    pub continue_aperiodicity: f64,
    /// With line timing, frames this long before a line's start still count (pickups).
    pub line_lead: f64,
    /// With line timing, frames this long after a line's end still count (held last notes).
    pub line_tail: f64,
    /// Unvoiced gaps of at most this many frames between two runs are filled in.
    pub max_gap_frames: usize,
    /// ...when the pitch on either side of the gap is within this many semitones.
    pub gap_semitones: f64,
    /// Median filter length, in frames, applied within each run.
    pub median_frames: usize,
    /// A frame this many semitones or more from its run's median is folded by octaves toward it.
    pub octave_jump: f64,
    /// Runs shorter than this many frames are dropped.
    pub min_run_frames: usize,
}

impl Default for PitchConfig {
    fn default() -> Self {
        PitchConfig {
            relative_floor_db: 40.0,
            min_rms: MIN_RMS,
            start_aperiodicity: 0.22,
            continue_aperiodicity: 0.35,
            line_lead: 0.25,
            line_tail: 0.60,
            max_gap_frames: 2,
            gap_semitones: 2.0,
            median_frames: 5,
            octave_jump: 10.0,
            min_run_frames: 3,
        }
    }
}

/// One raw YIN frame: its pitch (if any dip was found), how aperiodic it is and how loud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawFrame {
    pub midi: Option<f64>,
    pub aperiodicity: f64,
    pub rms: f64,
}

/// Extracts a cleaned vocal pitch contour in continuous MIDI semitones at [`FRAME_RATE`] Hz, with no line timing.
/// Returns `None` if the audio is too short or contains no voiced frames.
pub fn extract(samples: &[f32], sample_rate: u32) -> Option<Pitch> {
    extract_for_lines(samples, sample_rate, None, &PitchConfig::default())
}

/// Extracts a cleaned vocal pitch contour, keeping only frames near the given lyric lines when there are any.
pub fn extract_for_lines(
    samples: &[f32],
    sample_rate: u32,
    lines: Option<&[Line]>,
    config: &PitchConfig,
) -> Option<Pitch> {
    let raw = raw_frames(samples, sample_rate, MIN_HZ, MAX_HZ)?;
    let windows: Option<Vec<(f64, f64)>> = lines
        .filter(|l| l.iter().any(|line| line.end > line.start))
        .map(|l| l.iter().map(|line| (line.start - config.line_lead, line.end + config.line_tail)).collect());
    finish(clean(&raw, windows.as_deref(), config))
}

/// Bass guitar/synth range, including low B (30.87 Hz). Use an isolated bass stem.
pub fn extract_bass(samples: &[f32], sample_rate: u32) -> Option<Pitch> {
    let raw = raw_frames(samples, sample_rate, 28.0, 450.0)?;
    finish(clean(&raw, None, &PitchConfig::default()))
}

/// A cleaned monophonic contour within `min_hz..=max_hz`, for any range [`extract`] and [`extract_bass`] don't cover.
pub fn extract_range(samples: &[f32], sample_rate: u32, min_hz: f64, max_hz: f64) -> Option<Pitch> {
    if min_hz <= 0.0 || max_hz <= min_hz {
        return None;
    }
    let raw = raw_frames(samples, sample_rate, min_hz, max_hz)?;
    finish(clean(&raw, None, &PitchConfig::default()))
}

/// The uncleaned contour, as velvet-align 0.5 wrote it (for comparisons).
pub fn extract_raw(samples: &[f32], sample_rate: u32) -> Option<Pitch> {
    let raw = raw_frames(samples, sample_rate, MIN_HZ, MAX_HZ)?;
    finish(smooth_octaves(&raw.iter().map(|f| f.midi).collect::<Vec<_>>()))
}

fn finish(frames: Vec<Option<f64>>) -> Option<Pitch> {
    if frames.iter().all(Option::is_none) {
        return None;
    }
    let frames = frames.into_iter().map(|v| v.map(|m| (m * 100.0).round() / 100.0)).collect();
    Some(Pitch { rate: FRAME_RATE, frames })
}

/// Raw YIN frames at [`FRAME_RATE`]; `None` when the audio is shorter than one window.
pub fn raw_frames(samples: &[f32], sample_rate: u32, min_hz: f64, max_hz: f64) -> Option<Vec<RawFrame>> {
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

    let mut raw: Vec<RawFrame> = Vec::with_capacity(samples.len() / hop + 1);
    let mut start = 0;
    while start + window <= samples.len() {
        let frame = &samples[start..start + window];
        raw.push(frame_midi(frame, sample_rate, tau_min, tau_max, min_hz, max_hz));
        start += hop;
    }
    Some(raw)
}

/// Estimates continuous MIDI pitch for a single frame using YIN cumulative mean normalized difference.
fn frame_midi(frame: &[f32], sample_rate: u32, tau_min: usize, tau_max: usize, min_hz: f64, max_hz: f64) -> RawFrame {
    let mean_sq = frame.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / frame.len() as f64;
    let rms = mean_sq.sqrt();
    let unvoiced = RawFrame { midi: None, aperiodicity: 1.0, rms };
    if rms < MIN_RMS {
        return unvoiced;
    }

    let half = frame.len() - tau_max;
    if half < tau_max {
        return unvoiced;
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
            let Some((t, &val)) = cmnd[tau_min..tau_max]
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            else {
                return unvoiced;
            };
            if val > YIN_MAX_FALLBACK {
                return RawFrame { aperiodicity: val, ..unvoiced };
            }
            tau_min + t
        }
    };
    // Guard against subharmonic octave-below drops: if tau/2 also has a strong dip, prefer the fundamental.
    let half_center = tau / 2;
    let tau = if half_center >= tau_min {
        let lo = (half_center.saturating_sub(2)).max(tau_min);
        let hi = (half_center + 2).min(tau_max.saturating_sub(1));
        if lo <= hi {
            if let Some((offset, &val)) = cmnd[lo..=hi]
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            {
                if val <= YIN_MAX_FALLBACK && val <= cmnd[tau] * 1.35 { lo + offset } else { tau }
            } else {
                tau
            }
        } else {
            tau
        }
    } else {
        tau
    };
    let aperiodicity = cmnd[tau];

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
        return RawFrame { aperiodicity, ..unvoiced };
    }
    RawFrame { midi: Some(69.0 + 12.0 * (hz / 440.0).log2()), aperiodicity, rms }
}

/// Cleans raw frames into a contour of sung notes. `windows` are `[start, end]` seconds where singing is expected
/// (lyric lines with their lead and tail); `None` keeps the whole song.
pub fn clean(raw: &[RawFrame], windows: Option<&[(f64, f64)]>, config: &PitchConfig) -> Vec<Option<f64>> {
    let mut loud: Vec<f64> =
        raw.iter().filter(|f| f.midi.is_some() && f.rms >= config.min_rms).map(|f| f.rms).collect();
    if loud.is_empty() {
        return vec![None; raw.len()];
    }
    loud.sort_by(f64::total_cmp);
    let reference = loud[(loud.len() - 1) * 9 / 10];
    let floor = config.min_rms.max(reference * 10f64.powf(-config.relative_floor_db / 20.0));

    let inside = |i: usize| {
        let t = i as f64 / FRAME_RATE;
        windows.is_none_or(|w| w.iter().any(|&(a, b)| t >= a && t <= b))
    };
    let candidate: Vec<bool> = raw
        .iter()
        .enumerate()
        .map(|(i, f)| f.midi.is_some() && f.rms >= floor && f.aperiodicity <= config.continue_aperiodicity && inside(i))
        .collect();

    // Hysteresis: a run of candidate frames counts only if one of its frames is clearly periodic.
    let mut out: Vec<Option<f64>> = vec![None; raw.len()];
    for (a, b) in runs(&candidate) {
        if raw[a..b].iter().any(|f| f.aperiodicity <= config.start_aperiodicity) {
            for i in a..b {
                out[i] = raw[i].midi;
            }
        }
    }

    bridge_gaps(&mut out, config.max_gap_frames, config.gap_semitones);
    let voiced: Vec<bool> = out.iter().map(Option::is_some).collect();
    for (a, b) in runs(&voiced) {
        if b - a < config.min_run_frames {
            out[a..b].fill(None);
            continue;
        }
        fold_octaves(&mut out[a..b], config.octave_jump);
        median_in_place(&mut out[a..b], config.median_frames);
    }
    out
}

/// Half-open `[start, end)` index ranges of consecutive `true` values.
fn runs(flags: &[bool]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut start = None;
    for (i, &f) in flags.iter().enumerate() {
        match (f, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, flags.len()));
    }
    out
}

/// Fills unvoiced gaps of at most `max_gap` frames between two voiced frames within `semitones` of each other.
fn bridge_gaps(frames: &mut [Option<f64>], max_gap: usize, semitones: f64) {
    let mut i = 0;
    while i < frames.len() {
        let Some(left) = frames[i] else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < frames.len() && frames[j].is_none() && j - i - 1 < max_gap + 1 {
            j += 1;
        }
        let gap = j - i - 1;
        if gap > 0 && gap <= max_gap && j < frames.len() {
            if let Some(right) = frames[j] {
                if (right - left).abs() <= semitones {
                    for k in 1..=gap {
                        frames[i + k] = Some(left + (right - left) * k as f64 / (gap + 1) as f64);
                    }
                }
            }
        }
        i = j;
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Moves frames that sit an octave (or more) away from their run's median back toward it.
fn fold_octaves(run: &mut [Option<f64>], jump: f64) {
    let mut values: Vec<f64> = run.iter().flatten().copied().collect();
    if values.is_empty() {
        return;
    }
    let center = median(&mut values);
    for v in run.iter_mut().flatten() {
        while *v - center >= jump {
            *v -= 12.0;
        }
        while center - *v >= jump {
            *v += 12.0;
        }
    }
}

/// Median filter of odd length `len`, clipped at the run's ends.
fn median_in_place(run: &mut [Option<f64>], len: usize) {
    if len < 3 {
        return;
    }
    let half = len / 2;
    let source: Vec<f64> = run.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    for (i, slot) in run.iter_mut().enumerate() {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(source.len());
        let mut window: Vec<f64> = source[lo..hi].iter().copied().filter(|v| v.is_finite()).collect();
        if !window.is_empty() {
            *slot = Some(median(&mut window));
        }
    }
}

/// velvet-align 0.5's smoothing: a 3-frame median on voiced neighbours (kept for [`extract_raw`]).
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

    fn tone(hz: f64, seconds: f64, amp: f64, rate: u32) -> Vec<f32> {
        sine_wave(hz, seconds, rate).into_iter().map(|v| (v as f64 * amp / 0.4) as f32).collect()
    }

    fn silence(seconds: f64, rate: u32) -> Vec<f32> {
        vec![0.0; (seconds * rate as f64) as usize]
    }

    fn frame(midi: f64, aperiodicity: f64) -> RawFrame {
        RawFrame { midi: Some(midi), aperiodicity, rms: 0.2 }
    }

    const QUIET: RawFrame = RawFrame { midi: None, aperiodicity: 1.0, rms: 0.0 };

    fn voiced_at(p: &Pitch, from: f64, to: f64) -> usize {
        let (a, b) = ((from * p.rate) as usize, ((to * p.rate) as usize).min(p.frames.len()));
        p.frames[a..b].iter().flatten().count()
    }

    #[test]
    fn quiet_periodic_bleed_in_a_break_is_dropped() {
        // A loud sung note, a break holding a periodic "guitar" 41 dB down (just over the absolute floor), the
        // note again: 0.5 kept the bleed, the relative floor drops it.
        let r = 16_000;
        let mut audio = tone(220.0, 1.0, 0.9, r);
        audio.extend(tone(330.0, 1.0, 0.9 * 10f64.powf(-41.0 / 20.0), r));
        audio.extend(tone(220.0, 1.0, 0.9, r));
        let raw = extract_raw(&audio, r).unwrap();
        let clean = extract(&audio, r).unwrap();
        assert!(voiced_at(&raw, 1.2, 1.8) >= 10, "the old contour kept the bleed");
        assert_eq!(voiced_at(&clean, 1.2, 1.8), 0);
        assert!(voiced_at(&clean, 0.2, 0.8) >= 10 && voiced_at(&clean, 2.2, 2.8) >= 10);
    }

    #[test]
    fn a_short_blip_between_notes_is_dropped() {
        let r = 16_000;
        let mut audio = tone(220.0, 1.0, 0.5, r);
        audio.extend(silence(0.5, r));
        audio.extend(tone(600.0, 0.03, 0.5, r));
        audio.extend(silence(0.5, r));
        audio.extend(tone(220.0, 1.0, 0.5, r));
        let raw = extract_raw(&audio, r).unwrap();
        let clean = extract(&audio, r).unwrap();
        assert!(voiced_at(&raw, 1.3, 1.8) >= 1, "the old contour kept the blip");
        assert_eq!(voiced_at(&clean, 1.3, 1.8), 0);
        assert!(voiced_at(&clean, 0.2, 0.8) >= 10 && voiced_at(&clean, 2.3, 2.9) >= 10);
    }

    #[test]
    fn a_held_note_with_vibrato_and_a_consonant_gap_stays_one_run() {
        let r = 16_000;
        let n = (0.6 * r as f64) as usize;
        let mut audio: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / r as f64;
                // 6 Hz vibrato, +-30 cents around A3; integrate the frequency for the phase.
                let phase = TAU * 220.0 * (t - 0.3 * 0.0173 / (TAU * 6.0) * ((TAU * 6.0 * t).cos() - 1.0) * TAU);
                (0.5 * phase.sin()) as f32
            })
            .collect();
        audio.extend(silence(0.06, r));
        audio.extend(tone(220.0, 0.6, 0.5, r));
        let clean = extract(&audio, r).unwrap();
        let voiced: Vec<bool> = clean.frames.iter().map(Option::is_some).collect();
        assert_eq!(runs(&voiced).len(), 1, "{:?}", clean.frames);
        assert!(clean.frames.iter().flatten().all(|m| (m - 57.0).abs() < 0.6), "{:?}", clean.frames);
    }

    #[test]
    fn runs_need_one_clear_frame_and_a_minimum_length() {
        let c = PitchConfig::default();
        // Weak frames only: dropped. The same run with one clear frame: kept.
        assert!(clean(&[frame(60.0, 0.25); 6], None, &c).iter().all(Option::is_none));
        let mut run = vec![frame(60.0, 0.25); 6];
        run[3] = frame(60.0, 0.1);
        assert!(clean(&run, None, &c).iter().all(Option::is_some));
        // One and two clear frames alone are blips.
        let mut blips = vec![frame(60.0, 0.1); 8];
        blips.extend([QUIET; 4]);
        blips.extend([frame(72.0, 0.1)]);
        blips.extend([QUIET; 4]);
        blips.extend([frame(72.0, 0.1); 2]);
        blips.extend([QUIET; 4]);
        let out = clean(&blips, None, &c);
        assert!(out[..8].iter().all(Option::is_some));
        assert!(out[8..].iter().all(Option::is_none), "{out:?}");
    }

    #[test]
    fn gaps_bridge_octave_spikes_fold_and_lines_gate() {
        let c = PitchConfig::default();
        let mut frames = vec![frame(60.0, 0.1); 6];
        frames[2] = QUIET; // a consonant
        frames.push(frame(72.0, 0.1)); // an octave error at the end
        frames.extend([frame(60.0, 0.1); 3]);
        let out = clean(&frames, None, &c);
        assert!(out.iter().all(|m| m.is_some_and(|m| (m - 60.0).abs() < 0.01)), "{out:?}");

        // 40 frames (2 s) of singing; lines cover 0 to 0.5 s only, so with the 0.6 s tail frames past 1.1 s go.
        let song = vec![frame(60.0, 0.1); 40];
        let out = clean(&song, Some(&[(-0.25, 1.1)]), &c);
        assert!(out[..22].iter().all(Option::is_some));
        assert!(out[23..].iter().all(Option::is_none), "{out:?}");
    }
}
