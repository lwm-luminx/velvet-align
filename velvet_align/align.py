"""Aligns the lyric lines' letters to the model's frames, line by line inside the line timing when there is any
(more robust, and cheap), else the whole song at once. Returns each line's aligned characters for ``timing``."""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import ctc, text
from .timing import CharTime

# How far outside its line timing a line's letters may land: line timing is often a little early or late.
SLACK_SECONDS = 1.0


def tokens(line: str, token: Callable[[str], int | None]) -> list[tuple[int, int | None]]:
    """The line's letters as model tokens with their index in the line's NFC scalars; one word break token between
    words (index None); characters the model can't spell are skipped."""
    out: list[tuple[int, int | None]] = []
    word_break = token(" ")
    for index, character in enumerate(text.scalars(line)):
        if character.isspace():
            if word_break is not None and out and out[-1][1] is not None:
                out.append((word_break, None))
            continue
        value = token(character)
        if value is not None:
            out.append((value, index))
    while out and out[-1][1] is None:
        out.pop()
    return out


def _chars(spans: list[ctc.TokenSpan], line_tokens: list[tuple[int, int | None]], frame_seconds: float,
           first_frame: int) -> list[CharTime]:
    return [CharTime(index, (first_frame + span.start) * frame_seconds, (first_frame + span.end) * frame_seconds,
                     span.score)
            for span, (_, index) in zip(spans, line_tokens) if index is not None]


def align_lines(lines: list[str], times: list[float | None], log_probs: np.ndarray,
                token: Callable[[str], int | None], blank: int, frame_seconds: float) -> list[list[CharTime]]:
    """Each line's aligned characters (empty where it couldn't be aligned)."""
    frames = log_probs.shape[0]
    duration = frames * frame_seconds
    line_tokens = [tokens(line, token) for line in lines]
    if times and all(t is not None for t in times):
        out: list[list[CharTime]] = []
        for i, line in enumerate(line_tokens):
            if not line:
                out.append([])
                continue
            start = max(0.0, times[i] - SLACK_SECONDS)
            following = next((times[j] for j in range(i + 1, len(times)) if line_tokens[j]), None)
            end = min(duration, (following if following is not None else duration) + SLACK_SECONDS)
            first, last = int(start / frame_seconds), int(np.ceil(end / frame_seconds))
            spans = ctc.align(log_probs[first:last], [t for t, _ in line], blank)
            out.append(_chars(spans, line, frame_seconds, first) if spans else [])
        return out
    # No line timing: the whole song in one pass, a word break between lines.
    word_break = token(" ")
    flat: list[tuple[int, tuple[int, int | None]]] = []
    for i, line in enumerate(line_tokens):
        if not line:
            continue
        if flat and word_break is not None:
            flat.append((word_break, (i, None)))
        flat += [(t, (i, index)) for t, index in line]
    spans = ctc.align(log_probs, [t for t, _ in flat], blank) if flat else None
    out = [[] for _ in lines]
    if spans:
        for span, (_, (i, index)) in zip(spans, flat):
            if index is not None:
                out[i].append(CharTime(index, span.start * frame_seconds, span.end * frame_seconds, span.score))
    return out
