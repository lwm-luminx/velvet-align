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

fn chars(spans: &[ctc::TokenSpan], line: &[(usize, Option<usize>)], frame_seconds: f64, first: usize) -> Vec<CharTime> {
    spans
        .iter()
        .zip(line)
        .filter_map(|(span, (_, index))| {
            index.map(|index| CharTime {
                index,
                start: (first + span.start) as f64 * frame_seconds,
                end: (first + span.end) as f64 * frame_seconds,
                score: span.score,
            })
        })
        .collect()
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
    let frames = log_probs.frames;
    let duration = frames as f64 * frame_seconds;
    let line_tokens: Vec<_> = lines.iter().map(|l| tokens(l.as_ref(), vocabulary)).collect();
    if !times.is_empty() && times.iter().all(Option::is_some) {
        let mut out = vec![];
        let mut previous_end = 0.0f64;
        for (i, line) in line_tokens.iter().enumerate() {
            if line.is_empty() {
                out.push(vec![]);
                continue;
            }
            // Never before the previous line's last letter, never far past the next line's stamp.
            let start = (times[i].unwrap() - SLACK_SECONDS).max(0.0).max(previous_end);
            let following = (i + 1..times.len()).find(|&j| !line_tokens[j].is_empty()).map(|j| times[j].unwrap());
            let mut end = following.map_or(duration, |f| duration.min(f + OVERRUN_SECONDS));
            if end - start < frame_seconds * line.len() as f64 {
                end = duration.min(start + frame_seconds * line.len() as f64 * 2.0);
            }
            let first = (start / frame_seconds) as usize;
            let last = (end / frame_seconds).ceil() as usize;
            let ids: Vec<usize> = line.iter().map(|(t, _)| *t).collect();
            let found = ctc::align(&log_probs.slice(first, last), &ids, blank)
                .map(|spans| chars(&spans, line, frame_seconds, first))
                .unwrap_or_default();
            if let Some(last) = found.last() {
                previous_end = last.end;
            }
            out.push(found);
        }
        return out;
    }
    // No line timing: the whole song in one pass, a word break between lines.
    let word_break = vocabulary.token(' ');
    let mut flat: Vec<(usize, usize, Option<usize>)> = vec![];
    for (i, line) in line_tokens.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        if let Some(b) = word_break
            && !flat.is_empty()
        {
            flat.push((b, i, None));
        }
        flat.extend(line.iter().map(|(t, index)| (*t, i, *index)));
    }
    let mut out: Vec<Vec<CharTime>> = vec![vec![]; lines.len()];
    if flat.is_empty() {
        return out;
    }
    let ids: Vec<usize> = flat.iter().map(|(t, _, _)| *t).collect();
    if let Some(spans) = ctc::align(log_probs, &ids, blank) {
        for (span, (_, i, index)) in spans.iter().zip(&flat) {
            if let Some(index) = index {
                out[*i].push(CharTime {
                    index: *index,
                    start: span.start as f64 * frame_seconds,
                    end: span.end as f64 * frame_seconds,
                    score: span.score,
                });
            }
        }
    }
    out
}
