//! Aligns the lyric lines' letters to the model's frames, line by line inside the line timing when there is any
//! (more robust, and cheap), else the whole song at once. Returns each line's aligned characters for `timing`.

use crate::ctc::{self, LogProbs};
use crate::text;
use crate::timing::CharTime;

/// How much earlier than its line timing a line's letters may start: line timing is often a little late.
pub const SLACK_SECONDS: f64 = 1.0;
/// How far past the next line's stamp a line may run. Kept small: lines are aligned one at a time, and a wider
/// window lets a line's last word match a sound in the next line.
pub const OVERRUN_SECONDS: f64 = 0.25;

/// The model's vocabulary lookup: a char to its token (`' '` is the word break), if the model can spell it.
pub trait Tokens {
    fn token(&self, c: char) -> Option<usize>;
}

impl<F: Fn(char) -> Option<usize>> Tokens for F {
    fn token(&self, c: char) -> Option<usize> {
        self(c)
    }
}

/// The line's letters as model tokens with their index in the line's NFC scalars; one word break token between
/// words (index None); characters the model can't spell are skipped.
pub fn tokens(line: &str, vocabulary: &dyn Tokens) -> Vec<(usize, Option<usize>)> {
    let mut out: Vec<(usize, Option<usize>)> = vec![];
    let word_break = vocabulary.token(' ');
    for (index, c) in text::scalars(line).chars().enumerate() {
        if c.is_whitespace() {
            if let Some(b) = word_break
                && out.last().is_some_and(|(_, i)| i.is_some())
            {
                out.push((b, None));
            }
            continue;
        }
        if let Some(value) = vocabulary.token(c) {
            out.push((value, Some(index)));
        }
    }
    while out.last().is_some_and(|(_, i)| i.is_none()) {
        out.pop();
    }
    out
}

/// Each line's aligned characters (empty where it couldn't be aligned).
pub fn align_lines<S: AsRef<str>>(
    lines: &[S],
    times: &[Option<f64>],
    log_probs: &LogProbs,
    vocabulary: &dyn Tokens,
    blank: usize,
    frame_seconds: f64,
) -> Vec<Vec<CharTime>> {
    if !frame_seconds.is_finite() || frame_seconds <= 0.0 {
        return vec![vec![]; lines.len()];
    }
    let frames = log_probs.frames;
    let line_tokens: Vec<_> = lines.iter().map(|l| tokens(l.as_ref(), vocabulary)).collect();
    let mut out = vec![vec![]; lines.len()];
    // Each usable anchor opens a window containing that line and any untimed lines
    // before the next anchor. An untimed prefix gets its own window.
    let mut anchors = vec![];
    if times.len() == lines.len() {
        for (i, stamp) in times.iter().enumerate() {
            if let Some(t) = stamp
                && t.is_finite()
                && *t >= 0.0
                && !line_tokens[i].is_empty()
                && anchors.last().is_none_or(|&(_, previous)| *t > previous)
            {
                anchors.push((i, *t));
            }
        }
    }
    if anchors.first().is_none_or(|&(i, _)| i != 0) {
        anchors.insert(0, (0, 0.0));
    }
    anchors.push((lines.len(), frames as f64 * frame_seconds));
    let word_break = vocabulary.token(' ');
    let mut previous_end = 0;
    for pair in anchors.windows(2) {
        let [(begin, stamp), (end, following)] = [pair[0], pair[1]];
        let mut ids = vec![];
        let mut positions = vec![];
        for (i, line) in line_tokens.iter().enumerate().take(end).skip(begin) {
            if line.is_empty() {
                continue;
            }
            if let Some(b) = word_break
                && !ids.is_empty()
            {
                ids.push(b);
                positions.push(None);
            }
            for &(id, index) in line {
                ids.push(id);
                positions.push(index.map(|j| (i, j)));
            }
        }
        if ids.is_empty() {
            continue;
        }
        let first = (((stamp - SLACK_SECONDS) / frame_seconds) as usize).max(previous_end).min(frames);
        let mut last = (((following + OVERRUN_SECONDS) / frame_seconds).ceil() as usize).min(frames);
        // Allow a little extra space for a cramped single-line stamp, as before.
        if end == begin + 1 && last.saturating_sub(first) < ids.len() {
            last = (first + 2 * ids.len()).min(frames);
        }
        let window;
        let probs = if first == 0 && last == frames {
            log_probs
        } else {
            window = log_probs.slice(first, last);
            &window
        };
        let anchor = times
            .get(begin)
            .copied()
            .flatten()
            .filter(|t| times.len() == lines.len() && *t == stamp && !line_tokens[begin].is_empty())
            .map(|t| (t - first as f64 * frame_seconds, frame_seconds));
        if let Some(spans) = ctc::align_window(probs, &ids, blank, anchor) {
            for (span, position) in spans.iter().zip(positions) {
                if let Some((i, index)) = position {
                    previous_end = first + span.end;
                    out[i].push(CharTime {
                        index,
                        start: (first + span.start) as f64 * frame_seconds,
                        end: previous_end as f64 * frame_seconds,
                        score: span.score,
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(c: char) -> Option<usize> {
        match c.to_ascii_uppercase() {
            ' ' => Some(1),
            'A' => Some(2),
            'B' => Some(3),
            _ => None,
        }
    }

    #[test]
    fn align_lines_handles_mismatched_times_invalid_frame_seconds_and_unspellable_lines() {
        // 0 blank, 1 "|", 2 "A", 3 "B": frames spell A | B.
        let mut values = Vec::new();
        for t in [0, 2, 0, 1, 0, 3, 0] {
            let mut row = [-4.0f32; 4];
            row[t] = -0.05;
            values.extend(row);
        }
        let lp = LogProbs::new(7, 4, values);

        // Mismatched times.len() != lines.len() falls back to whole-song alignment instead of panicking.
        let short_times = align_lines(&["A", "B"], &[Some(0.0)], &lp, &vocab, 0, 0.02);
        assert_eq!(short_times.len(), 2);
        assert_eq!(short_times[0].len(), 1);
        assert_eq!(short_times[1].len(), 1);

        let long_times = align_lines(&["A", "B"], &[Some(0.0), Some(0.05), Some(0.1)], &lp, &vocab, 0, 0.02);
        assert_eq!(long_times.len(), 2);
        assert_eq!(long_times[0].len(), 1);

        let empty_times = align_lines(&["A", "B"], &[], &lp, &vocab, 0, 0.02);
        assert_eq!(empty_times.len(), 2);
        assert_eq!(empty_times[1].len(), 1);

        // Invalid frame_seconds returns empty char lists without dividing by zero.
        for bad in [0.0, -0.02, f64::NAN, f64::INFINITY] {
            let res = align_lines(&["A", "B"], &[Some(0.0), Some(0.1)], &lp, &vocab, 0, bad);
            assert_eq!(res, vec![vec![], vec![]]);
        }

        // Unspellable lines keep their slots empty while surrounding lines align.
        let mixed = align_lines(&["!!!", "123 A!", ""], &[Some(0.0), Some(0.0), Some(0.1)], &lp, &vocab, 0, 0.02);
        assert!(mixed[0].is_empty());
        assert_eq!(mixed[1].len(), 1);
        assert_eq!(mixed[1][0].index, 4);
        assert!(mixed[2].is_empty());
    }
}
