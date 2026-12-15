//! CTC forced alignment: the most likely path of a known transcript through a model's per-frame log probabilities.

/// Frames x vocabulary log probabilities (log softmax), row by row.
#[derive(Clone, Debug)]
pub struct LogProbs {
    pub frames: usize,
    pub vocabulary: usize,
    pub values: Vec<f32>,
}

impl LogProbs {
    pub fn new(frames: usize, vocabulary: usize, values: Vec<f32>) -> LogProbs {
        assert_eq!(values.len(), frames * vocabulary);
        LogProbs { frames, vocabulary, values }
    }

    #[inline]
    pub fn at(&self, frame: usize, token: usize) -> f32 {
        self.values[frame * self.vocabulary + token]
    }

    /// Frames `start..end` only (clamped).
    pub fn slice(&self, start: usize, end: usize) -> LogProbs {
        let start = start.min(self.frames);
        let end = end.clamp(start, self.frames);
        LogProbs::new(
            end - start,
            self.vocabulary,
            self.values[start * self.vocabulary..end * self.vocabulary].to_vec(),
        )
    }

    /// Appends another chunk's frames.
    pub fn extend(&mut self, other: &LogProbs) {
        assert_eq!(self.vocabulary, other.vocabulary);
        self.values.extend_from_slice(&other.values);
        self.frames += other.frames;
    }
}

/// One transcript token's frames (`end` exclusive) and its mean probability over them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
    pub score: f64,
}

/// Aligns `tokens` to `log_probs`. Each token takes one or more frames in order, with blanks between; a repeated
/// token needs a blank between its two. None when the audio is too short for the transcript.
pub fn align(log_probs: &LogProbs, tokens: &[usize], blank: usize) -> Option<Vec<TokenSpan>> {
    align_window(log_probs, tokens, blank, None)
}

/// The edges of an anchored window may contain other singing. Allow either
/// edge blank to absorb it at a small cost relative to the best token.
/// Treat both edges alike so a weak early match cannot skip the whole line.
pub(crate) fn align_window(
    log_probs: &LogProbs,
    tokens: &[usize],
    blank: usize,
    anchor: Option<(f64, f64)>,
) -> Option<Vec<TokenSpan>> {
    if log_probs.vocabulary == 0 || blank >= log_probs.vocabulary {
        return None;
    }
    if tokens.iter().any(|&t| t >= log_probs.vocabulary) {
        return None;
    }
    if log_probs.values.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
        return None;
    }
    let frames = log_probs.frames;
    if tokens.is_empty() {
        return Some(vec![]);
    }
    let repeats = tokens.windows(2).filter(|w| w[0] == w[1]).count();
    if frames < tokens.len() + repeats {
        return None;
    }
    // The extended transcript: blank, t1, blank, t2, ..., blank.
    let mut states = vec![blank];
    for &token in tokens {
        states.push(token);
        states.push(blank);
    }
    let count = states.len();
    let neg = f64::NEG_INFINITY;
    let mut score = vec![neg; count];
    let mut next = vec![neg; count];
    // 0 stay, 1 from the previous state, 2 skipping a blank.
    let mut back = vec![0u8; frames * count];
    let emit = |t: usize, s: usize| log_probs.at(t, states[s]) as f64;
    let edge = |t: usize| {
        let row = &log_probs.values[t * log_probs.vocabulary..(t + 1) * log_probs.vocabulary];
        let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        // A true match should still beat skipping the same sound at the edge.
        (best - 0.1).max(emit(t, 0))
    };
    score[0] = if anchor.is_some() { edge(0) } else { emit(0, 0) };
    score[1] = emit(0, 1);
    let allow_skip: Vec<bool> =
        (0..count).map(|s| s >= 2 && states[s] != blank && states[s] != states[s - 2]).collect();
    for t in 1..frames {
        for s in 0..count {
            // Ties go to the first choice, as numpy's argmax does.
            let mut best = score[s];
            let mut how = 0u8;
            if s >= 1 && score[s - 1] > best {
                best = score[s - 1];
                how = 1;
            }
            if allow_skip[s] && score[s - 2] > best {
                best = score[s - 2];
                how = 2;
            }
            next[s] = best + emit(t, s);
            back[t * count + s] = how;
        }
        if let Some((stamp, seconds)) = anchor {
            let edge = edge(t);
            // Prefer the intended repetition when two matches sound alike. After
            // the anchor, waiting costs one log-probability unit per second.
            let wait = if t as f64 * seconds >= stamp { seconds } else { 0.0 };
            next[0] = score[0] + edge - wait;
            next[count - 1] = score[count - 1].max(score[count - 2]) + edge;
        }
        std::mem::swap(&mut score, &mut next);
    }
    // End on the last token or the final blank.
    let end_state = if score[count - 1] >= score[count - 2] { count - 1 } else { count - 2 };
    if !score[end_state].is_finite() {
        return None;
    }
    let mut path = vec![0usize; frames];
    let mut s = end_state;
    for t in (0..frames).rev() {
        path[t] = s;
        s -= back[t * count + s] as usize;
    }
    let mut spans = Vec::with_capacity(tokens.len());
    for index in 0..tokens.len() {
        let state = 2 * index + 1;
        let hits: Vec<usize> = (0..frames).filter(|&t| path[t] == state).collect();
        let (&first, &last) = (hits.first()?, hits.last()?);
        let probability = hits.iter().map(|&t| emit(t, state).exp()).sum::<f64>() / hits.len() as f64;
        spans.push(TokenSpan { start: first, end: last + 1, score: probability });
    }
    Some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log(probs: &[[f64; 3]]) -> LogProbs {
        LogProbs::new(probs.len(), 3, probs.iter().flat_map(|r| r.iter().map(|p| p.ln() as f32)).collect())
    }

    #[test]
    fn aligns_a_known_transcript() {
        // Vocabulary: 0 blank, 1 "A", 2 "B". Frames: blank, A, A, blank, B, blank.
        let mut probs = [[0.05; 3]; 6];
        for (frame, token) in [0, 1, 1, 0, 2, 0].into_iter().enumerate() {
            probs[frame][token] = 0.9;
        }
        let spans = align(&log(&probs), &[1, 2], 0).unwrap();
        assert_eq!(spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(), [(1, 3), (4, 5)]);
        assert!(spans[0].score > 0.8);
        // A repeated token needs a blank between.
        let mut probs = [[0.05; 3]; 5];
        for (frame, token) in [1, 0, 1, 0, 0].into_iter().enumerate() {
            probs[frame][token] = 0.9;
        }
        let spans = align(&log(&probs), &[1, 1], 0).unwrap();
        assert_eq!(spans.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(), [(0, 1), (2, 3)]);
        assert!(align(&log(&probs[..1]), &[1, 1], 0).is_none());
    }

    #[test]
    fn guards_vocabulary_tokens_repeats_nan_inf_ties_and_slicing() {
        // Invalid vocabulary, blank, or token index.
        assert!(align(&LogProbs::new(0, 0, vec![]), &[], 0).is_none());
        let one_frame = log(&[[0.1, 0.8, 0.1]]);
        assert!(align(&one_frame, &[1], 3).is_none());
        assert!(align(&one_frame, &[3], 0).is_none());

        // Empty tokens and 0-frame vs 1-frame 1-token.
        let zero_frames = LogProbs::new(0, 3, vec![]);
        assert_eq!(align(&zero_frames, &[], 0), Some(vec![]));
        assert!(align(&zero_frames, &[1], 0).is_none());
        let single = align(&one_frame, &[1], 0).unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!((single[0].start, single[0].end), (0, 1));
        assert!((single[0].score - 0.8).abs() < 1e-5);

        // Repeated tokens [1, 1] require at least 3 frames (token, blank, token): 2 frames must fail, 3 succeeds.
        let two_frames = log(&[[0.05, 0.9, 0.05], [0.05, 0.9, 0.05]]);
        assert!(align(&two_frames, &[1, 1], 0).is_none());
        assert_eq!(
            align(&two_frames, &[1, 2], 0).unwrap().iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(),
            [(0, 1), (1, 2)]
        );
        let three_frames = log(&[[0.05, 0.9, 0.05], [0.9, 0.05, 0.05], [0.05, 0.9, 0.05]]);
        assert_eq!(
            align(&three_frames, &[1, 1], 0).unwrap().iter().map(|s| (s.start, s.end)).collect::<Vec<_>>(),
            [(0, 1), (2, 3)]
        );

        // -inf log-probs: impossible path returns None; sole finite path succeeds.
        let neg = f32::NEG_INFINITY;
        let all_neg = LogProbs::new(2, 3, vec![neg; 6]);
        assert!(align(&all_neg, &[1], 0).is_none());
        let sparse = LogProbs::new(2, 3, vec![neg, -0.1, neg, -0.2, neg, neg]);
        let sparse_spans = align(&sparse, &[1], 0).unwrap();
        assert_eq!((sparse_spans[0].start, sparse_spans[0].end), (0, 1));

        // NaN and +inf log-probs are rejected without leaking NaN scores.
        let with_nan = LogProbs::new(1, 3, vec![-1.0, f32::NAN, -1.0]);
        assert!(align(&with_nan, &[1], 0).is_none());
        let with_pos_inf = LogProbs::new(1, 3, vec![-1.0, f32::INFINITY, -1.0]);
        assert!(align(&with_pos_inf, &[1], 0).is_none());

        // Tie-breaking: on uniform probabilities, stay beats step/skip, and final blank wins on end tie.
        let uniform = LogProbs::new(3, 3, vec![-(3.0f32.ln()); 9]);
        let tied = align(&uniform, &[1], 0).unwrap();
        // End tie picks final blank (frame 2 = blank); earlier frames stay in blank until stepping or stay in token.
        assert_eq!(tied.len(), 1);
        assert!(tied[0].end <= 2);

        // LogProbs::slice clamps out-of-range and inverted bounds.
        let mut lp = three_frames.clone();
        assert_eq!(lp.slice(10, 20).frames, 0);
        assert_eq!(lp.slice(2, 1).frames, 0);
        assert_eq!(lp.slice(1, 99).frames, 2);
        lp.extend(&one_frame);
        assert_eq!(lp.frames, 4);
    }
}
