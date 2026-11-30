"""velvet-align on real public domain songs, without the models: the words come from tests/public_domain (fetched from
their sources by fetch.py, never committed). Skipped until fetched: run ``python tests/public_domain/fetch.py`` once,
or set ``VELVET_ALIGN_FETCH=1`` to fetch on the way."""

from __future__ import annotations

import importlib.util
import os
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from velvet_align import align, lyrics, text, timing

HERE = Path(__file__).resolve().parent / "public_domain"
_spec = importlib.util.spec_from_file_location("public_domain_fetch", HERE / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

FRAME = 0.02
LEAD = 5          # blank frames before the first letter
PER_TOKEN = 3     # frames each letter holds, then one blank


def _songs() -> list[dict]:
    return fetch.manifest()["songs"]


def _lines(song: dict) -> list[str]:
    path = fetch.lyrics_path(song)
    if not path.exists() and os.environ.get("VELVET_ALIGN_FETCH") == "1":
        fetch.fetch(only={song["id"]})
    if not path.exists():
        pytest.skip(f"{song['id']} isn't fetched: python tests/public_domain/fetch.py")
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


SONGS = pytest.mark.parametrize("song", _songs(), ids=lambda s: s["id"])


def test_the_manifest_says_where_everything_comes_from():
    for song in _songs():
        assert song["lyrics"]["raw"].startswith("https://en.wikisource.org/")
        assert "Public domain" in song["lyrics"]["license"]
        assert song["published"] < 1931
        if song.get("recording"):
            assert song["recording"]["download"].startswith("https://commons.wikimedia.org/wiki/Special:FilePath/")
            assert "Public domain" in song["recording"]["license"] and song["recording"]["year"] < 1926


def test_wikisource_markup_comes_off():
    page = ("{{header|title=X}}\n<poem>\n'''Chorus.'''\n[[w:Something|Some]] words<ref>a note</ref>\n\n"
            "''more'' words&nbsp;here\n</poem>\n<poem>Verse 2\nlast line</poem>")
    assert fetch.sung_lines(page) == ["Some words", "more words here", "last line"]


@SONGS
def test_syllables_join_back_into_every_line(song):
    for line in _lines(song):
        body = text.scalars(line)
        pieces = text.split_line(body)
        assert "".join(pieces) == body
        assert "".join(text.syllables(body)) == body


@SONGS
def test_every_syllable_with_letters_has_a_vowel_sound(song):
    vowels = set("aeiouyAEIOUY")
    for line in _lines(song):
        for piece in text.split_line(text.scalars(line)):
            word = "".join(c for c in piece if c.isalpha())
            if len(word) > 1 and not any(c in vowels for c in word):
                # A piece of letters with no vowel can't be sung as a syllable.
                pytest.fail(f"{song['id']}: syllable {piece!r} has no vowel")


@SONGS
def test_digests_are_stable_and_ignore_spacing(song):
    lines = _lines(song)
    for line in lines:
        assert len(text.digest(line)) == 16
        assert text.digest(f"  {line}  ") == text.digest(line)
        assert text.digest(unicodedata.normalize("NFD", line)) == text.digest(line)
    assert text.lyric_version(lines) == text.lyric_version(list(lines))


def _spelled(lines: list[str]):
    """Log probabilities that sing ``lines`` letter by letter, the way the whole-song pass reads them (a word break
    between lines), and where each line's first letter lands."""
    vocab = {"<pad>": 0, "|": 1}
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ'":
        vocab[c] = len(vocab)

    def token(c):
        return vocab["|"] if c == " " else vocab.get(c.upper())

    sequence: list[int] = []
    starts: list[float | None] = []
    for line in lines:
        tokens = align.tokens(line, token)
        if not tokens:
            starts.append(None)
            continue
        if sequence:
            sequence.append(vocab["|"])
        starts.append((LEAD + len(sequence) * (PER_TOKEN + 1)) * FRAME)
        sequence += [t for t, _ in tokens]
    frames = [f for t in sequence for f in [t] * PER_TOKEN + [0]]
    probs = np.full((LEAD + len(frames) + LEAD, len(vocab)), 0.01)
    # As with a real model, silence is likelier than a letter that isn't being sung.
    probs[:, 0] = 0.03
    probs[:LEAD, 0] = 0.95
    for i, t in enumerate(frames):
        probs[LEAD + i, t] = 0.95
    probs[LEAD + len(frames):, 0] = 0.95
    probs /= probs.sum(1, keepdims=True)
    return np.log(probs), token, starts


@SONGS
def test_a_whole_song_aligns_line_by_line(song):
    lines = _lines(song)
    log_probs, token, starts = _spelled(lines)
    aligned = align.align_lines(lines, [None] * len(lines), log_probs, token, 0, FRAME)
    for line, chars, start in zip(lines, aligned, starts):
        if start is None:
            assert chars == []
            continue
        assert chars[0].start == pytest.approx(start), line
        assert [c.start for c in chars] == sorted(c.start for c in chars)
    timed = [timing.syllable_line(line, chars, None, None) for line, chars in zip(lines, aligned)]
    assert not [t for t in timed if t.get("flag")]
    sung = [t["start"] for t in timed if t["syllables"]]
    assert sung == sorted(sung)


def _windowed(song, shift: float):
    lines = _lines(song)
    log_probs, token, starts = _spelled(lines)
    if any(s is None for s in starts):
        pytest.skip("a line the model can't spell has no line timing")
    aligned = align.align_lines(lines, [s + shift for s in starts], log_probs, token, 0, FRAME)
    return [chars[0].start for chars in aligned], [chars[-1].end for chars in aligned], starts


@SONGS
def test_line_timing_a_little_early_still_finds_each_line(song):
    found, _, starts = _windowed(song, -0.3)
    assert found == pytest.approx(starts)


@SONGS
@pytest.mark.xfail(strict=False, reason="known: with line timing later than the singing, a line's window runs past "
                   "the next line's first letters, and its last letter can land on the same letter there")
def test_line_timing_a_little_late_keeps_each_line_out_of_the_next(song):
    found, ends, starts = _windowed(song, 0.3)
    assert found == pytest.approx(starts)
    assert all(end <= start for end, start in zip(ends, starts[1:]))


@SONGS
def test_lrc_and_ttml_round_trip(song, tmp_path: Path):
    lines = _lines(song)
    lrc = "".join(f"[{int(i * 4.5) // 60:02d}:{i * 4.5 % 60:05.2f}]{line}\n" for i, line in enumerate(lines))
    (tmp_path / "song.lrc").write_text(lrc, encoding="utf-8")
    words = lyrics.from_file(tmp_path / "song.lrc")
    assert words.lines == lines and words.times == pytest.approx([i * 4.5 for i in range(len(lines))])
    log_probs, token, starts = _spelled(lines)
    aligned = align.align_lines(lines, [None] * len(lines), log_probs, token, 0, FRAME)
    timed = [timing.syllable_line(line, chars, None, None) for line, chars in zip(lines, aligned)]
    back = lyrics.parse_ttml_lines(timing.ttml(lines, timed, song["title"], song["words_and_music"]))
    assert [w for _, w in back] == lines
    assert [t for t, _ in back] == pytest.approx([t["start"] for t in timed], abs=0.001)


@SONGS
def test_the_timing_file_keeps_no_words(song):
    lines = _lines(song)
    log_probs, token, _ = _spelled(lines)
    aligned = align.align_lines(lines, [None] * len(lines), log_probs, token, 0, FRAME)
    timed = [timing.syllable_line(line, chars, None, None) for line, chars in zip(lines, aligned)]
    document = timing.document(timing.Recording(title=song["title"]), [], lines, timed, "test")
    dumped = repr(document["lines"])
    for line in lines:
        for word in line.split():
            letters = "".join(c for c in word if c.isalpha())
            if len(letters) > 3:
                assert letters not in dumped
