"""CTC forced alignment: the most likely path of a known transcript through a model's per-frame log probabilities.

Small and dependency-free beyond numpy (torchaudio's ``forced_align`` is deprecated), so it's tested without the
models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TokenSpan:
    """One transcript token's frames (``end`` exclusive) and its mean probability over them."""
    start: int
    end: int
    score: float


def align(log_probs: np.ndarray, tokens: list[int], blank: int = 0) -> list[TokenSpan] | None:
    """Aligns ``tokens`` to ``log_probs`` (frames x vocabulary, log softmax). Each token takes one or more frames in
    order, with blanks between; a repeated token needs a blank between its two. None when the audio is too short for
    the transcript."""
    frames = log_probs.shape[0]
    if not tokens:
        return []
    # The extended transcript: blank, t1, blank, t2, ..., blank.
    states = [blank]
    for token in tokens:
        states += [token, blank]
    count = len(states)
    if frames < len(tokens):
        return None
    neg = -np.inf
    score = np.full((frames, count), neg, dtype=np.float64)
    back = np.zeros((frames, count), dtype=np.int8)  # 0 stay, 1 from previous state, 2 skip a blank
    emit = log_probs[:, states]
    score[0, 0] = emit[0, 0]
    score[0, 1] = emit[0, 1]
    allow_skip = np.zeros(count, dtype=bool)
    for s in range(2, count):
        allow_skip[s] = states[s] != blank and states[s] != states[s - 2]
    for t in range(1, frames):
        previous = score[t - 1]
        stay = previous
        step = np.concatenate(([neg], previous[:-1]))
        skip = np.where(allow_skip, np.concatenate(([neg, neg], previous[:-2])), neg)
        choices = np.stack([stay, step, skip])
        best = np.argmax(choices, axis=0)
        score[t] = choices[best, np.arange(count)] + emit[t]
        back[t] = best
    # End on the last token or the final blank.
    end_state = count - 1 if score[-1, count - 1] >= score[-1, count - 2] else count - 2
    if not np.isfinite(score[-1, end_state]):
        return None
    path = np.zeros(frames, dtype=np.int64)
    s = end_state
    for t in range(frames - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: list[TokenSpan] = []
    for index in range(len(tokens)):
        state = 2 * index + 1
        hits = np.nonzero(path == state)[0]
        if len(hits) == 0:
            return None
        probability = float(np.exp(emit[hits, state]).mean())
        spans.append(TokenSpan(int(hits[0]), int(hits[-1]) + 1, probability))
    return spans
