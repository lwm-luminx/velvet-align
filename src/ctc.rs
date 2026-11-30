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
    let frames = log_probs.frames;
    if tokens.is_empty() {
        return Some(vec![]);
    }
    // The extended transcript: blank, t1, blank, t2, ..., blank.
    let mut states = vec![blank];
    for &token in tokens {
        states.push(token);
        states.push(blank);
    }
    let count = states.len();
    if frames < tokens.len() {
        return None;
    }
    let neg = f64::NEG_INFINITY;
    let mut score = vec![neg; count];
    let mut next = vec![neg; count];
    // 0 stay, 1 from the previous state, 2 skipping a blank.
    let mut back = vec![0u8; frames * count];
    let emit = |t: usize, s: usize| log_probs.at(t, states[s]) as f64;
    score[0] = emit(0, 0);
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
}
