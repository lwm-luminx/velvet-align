//! How clean a timing file's melody is: voiced frames away from the lyrics, blips, syllable note coverage and churn.
//! Compares two runs of the same song (say velvet-align 0.5 against 0.6) without any ground truth pitch.
//!
//! `cargo run --example pitch_stats -- old.json new.json` (or one file, or `--reclean` to apply the line gate and
//! run cleanup to an old file's contour, an estimate that cannot see loudness or periodicity).

use serde_json::Value;

use crate::pitch::PitchConfig;
use crate::timing::{Line, Pitch};

/// What one timing file's melody looks like.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PitchStats {
    pub seconds: f64,
    pub voiced_frames: usize,
    /// Voiced frames outside every line's `[start - lead, end + tail]` window.
    pub off_lyric_frames: usize,
    /// Voiced frames inside the windows.
    pub in_lyric_frames: usize,
    /// Voiced runs shorter than the configured minimum.
    pub blips: usize,
    pub syllables: usize,
    pub syllables_with_notes: usize,
    /// Changes of rounded semitone between consecutive voiced frames inside the windows.
    pub note_changes: usize,
}

impl PitchStats {
    pub fn off_lyric_share(&self) -> f64 {
        self.off_lyric_frames as f64 / self.voiced_frames.max(1) as f64
    }
    pub fn blips_per_minute(&self) -> f64 {
        self.blips as f64 * 60.0 / self.seconds.max(1e-9)
    }
    pub fn churn_per_second(&self) -> f64 {
        self.note_changes as f64 / self.seconds.max(1e-9)
    }
    pub fn add(&mut self, other: &PitchStats) {
        self.seconds += other.seconds;
        self.voiced_frames += other.voiced_frames;
        self.off_lyric_frames += other.off_lyric_frames;
        self.in_lyric_frames += other.in_lyric_frames;
        self.blips += other.blips;
        self.syllables += other.syllables;
        self.syllables_with_notes += other.syllables_with_notes;
        self.note_changes += other.note_changes;
    }
}

/// The pitch contour and lines of a timing document (`velvet-syllables/1`).
pub fn parts(document: &Value) -> Option<(Pitch, Vec<Line>)> {
    let pitch: Pitch = serde_json::from_value(document.get("pitch")?.clone()).ok()?;
    let lines: Vec<Line> =
        serde_json::from_value(document.get("lines").cloned().unwrap_or(Value::Null)).unwrap_or_default();
    Some((pitch, lines))
}

fn windows(lines: &[Line], config: &PitchConfig) -> Vec<(f64, f64)> {
    lines.iter().filter(|l| l.end > l.start).map(|l| (l.start - config.line_lead, l.end + config.line_tail)).collect()
}

/// Measures a contour against its lines.
pub fn measure(pitch: &Pitch, lines: &[Line], config: &PitchConfig) -> PitchStats {
    let windows = windows(lines, config);
    let inside = |i: usize| {
        let t = i as f64 / pitch.rate;
        windows.iter().any(|&(a, b)| t >= a && t <= b)
    };
    let mut stats = PitchStats { seconds: pitch.frames.len() as f64 / pitch.rate, ..Default::default() };
    let mut run = 0usize;
    let mut previous: Option<i64> = None;
    for (i, frame) in pitch.frames.iter().enumerate() {
        match frame {
            Some(midi) => {
                stats.voiced_frames += 1;
                run += 1;
                if inside(i) {
                    stats.in_lyric_frames += 1;
                    let note = midi.round() as i64;
                    if previous.is_some_and(|p| p != note) {
                        stats.note_changes += 1;
                    }
                    previous = Some(note);
                } else {
                    stats.off_lyric_frames += 1;
                    previous = None;
                }
            }
            None => {
                if run > 0 && run < config.min_run_frames {
                    stats.blips += 1;
                }
                run = 0;
                previous = None;
            }
        }
    }
    if run > 0 && run < config.min_run_frames {
        stats.blips += 1;
    }
    for line in lines {
        stats.syllables += line.syllables.len();
        stats.syllables_with_notes += line.syllables.iter().filter(|s| s.midi.is_some()).count();
    }
    stats
}

/// Applies the line gate and run cleanup to an existing contour (no loudness or periodicity: an estimate of what a
/// re-time would give).
pub fn reclean(pitch: &Pitch, lines: &[Line], config: &PitchConfig) -> Pitch {
    let windows = windows(lines, config);
    let raw: Vec<crate::pitch::RawFrame> = pitch
        .frames
        .iter()
        .map(|m| crate::pitch::RawFrame { midi: *m, aperiodicity: if m.is_some() { 0.0 } else { 1.0 }, rms: 1.0 })
        .collect();
    let gate = if windows.is_empty() { None } else { Some(windows.as_slice()) };
    let mut frames = crate::pitch::clean(&raw, gate, config);
    for f in frames.iter_mut().flatten() {
        *f = (*f * 100.0).round() / 100.0;
    }
    Pitch { rate: pitch.rate, frames }
}

/// One line of the report.
pub fn row(name: &str, s: &PitchStats) -> String {
    format!(
        "{name:<40} {:>7.1}s voiced {:>6}  off-lyric {:>5.1}%  blips/min {:>6.2}  notes {:>4}/{:<4}  churn/s {:>5.2}",
        s.seconds,
        s.voiced_frames,
        100.0 * s.off_lyric_share(),
        s.blips_per_minute(),
        s.syllables_with_notes,
        s.syllables,
        s.churn_per_second()
    )
}

/// How `new` compares with `old`, in the plan's targets.
pub fn compare(old: &PitchStats, new: &PitchStats) -> String {
    let change = |a: f64, b: f64| if a > 0.0 { format!("{:+.0}%", 100.0 * (b - a) / a) } else { "n/a".into() };
    let kept = |a: usize, b: usize| if a > 0 { format!("{:.1}%", 100.0 * b as f64 / a as f64) } else { "n/a".into() };
    format!(
        "off-lyric frames {}  blips {}  in-lyric frames kept {}  syllable notes kept {}  churn {}",
        change(old.off_lyric_frames as f64, new.off_lyric_frames as f64),
        change(old.blips as f64, new.blips as f64),
        kept(old.in_lyric_frames, new.in_lyric_frames),
        kept(old.syllables_with_notes, new.syllables_with_notes),
        change(old.note_changes as f64, new.note_changes as f64)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::Syllable;

    fn line(start: f64, end: f64) -> Line {
        let syllable = Syllable {
            length: 1,
            start,
            end,
            confidence: 1.0,
            note: None,
            midi: Some(60),
            original_midi: None,
            original_note: None,
        };
        Line { digest: "d".into(), start, end, syllables: vec![syllable], flag: None }
    }

    #[test]
    fn counts_off_lyric_frames_blips_and_churn() {
        // 4 s at 20 fps; a line from 1 to 2 s. Voiced: 0.0-0.5 s (off), 1.0-2.0 s (in, one note change), a blip at
        // 3.5 s.
        let mut frames = vec![None; 80];
        for f in frames.iter_mut().take(10) {
            *f = Some(50.0);
        }
        for (i, f) in frames.iter_mut().enumerate().take(40).skip(20) {
            *f = Some(if i < 30 { 60.0 } else { 62.0 });
        }
        frames[70] = Some(70.0);
        let pitch = Pitch { rate: 20.0, frames };
        let lines = vec![line(1.0, 2.0)];
        let config = PitchConfig::default();
        let s = measure(&pitch, &lines, &config);
        assert_eq!((s.voiced_frames, s.off_lyric_frames, s.in_lyric_frames), (31, 11, 20));
        assert_eq!((s.blips, s.note_changes, s.syllables_with_notes), (1, 1, 1));

        let cleaned = measure(&reclean(&pitch, &lines, &config), &lines, &config);
        assert_eq!((cleaned.off_lyric_frames, cleaned.blips, cleaned.in_lyric_frames), (0, 0, 20));
    }
}
