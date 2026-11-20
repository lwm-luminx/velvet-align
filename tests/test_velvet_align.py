"""velvet-align without the models: text rules in step with StaffKit, the CTC aligner on made-up probabilities, the
timing file's shape, the lyric sources and the MusicBrainz mapping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from velvet_align import align, ctc, identity, lyrics, text, timing
from velvet_align.timing import CharTime, Recording, WorkLink


# The same vectors as StaffKit's LyricTimingSyncTests and the API's LyricTiming spec.
@pytest.mark.parametrize("line,expected", [
    ("Don't wait for me, Josephine!", "6697a48061005014"),
    ("  Something is shining inside me ", "c2537f7011bdcb4a"),
    ("Café — ½ 12", "ca454435266513e9"),
    ("", "e3b0c44298fc1c14"),
])
def test_digests_match_staffkit_and_the_api(line, expected):
    assert text.digest(line) == expected


# The same cases as StaffKit's SyllableCaptionsTests.
def test_syllables_join_back_and_match_staffkit():
    for line in ["Defying gravity!", "(Oh) I walked a mile in rain gone by", "Don't stop us now", "♪", "",
                 "  Little table, purple and blues  ", "Supercalifragilisticexpialidocious"]:
        assert "".join(text.split_line(line)) == line
    assert text.split_line("Defying gravity") == ["De", "fy", "ing ", "gra", "vi", "ty"]
    assert text.split_line("little table") == ["lit", "tle ", "ta", "ble"]
    assert text.split_line("I loved the time") == ["I ", "loved ", "the ", "time"]
    assert text.split_line("(Oh") == ["(Oh"]


def test_dictionary_counts_merge_spelling_pieces():
    counts = {"every": 2}.get
    assert text.split_line("every day", counts=lambda w: counts(w.lower())) == ["eve", "ry ", "day"]


def test_ctc_aligns_a_known_transcript():
    # Vocabulary: 0 blank, 1 "A", 2 "B". Frames: blank, A, A, blank, B, blank.
    probs = np.full((6, 3), 0.05)
    for frame, token in enumerate([0, 1, 1, 0, 2, 0]):
        probs[frame, token] = 0.9
    spans = ctc.align(np.log(probs), [1, 2])
    assert [(s.start, s.end) for s in spans] == [(1, 3), (4, 5)]
    assert spans[0].score == pytest.approx(0.9)
    # A repeated token needs a blank between.
    probs = np.full((5, 3), 0.05)
    for frame, token in enumerate([1, 0, 1, 0, 0]):
        probs[frame, token] = 0.9
    assert [(s.start, s.end) for s in ctc.align(np.log(probs), [1, 1])] == [(0, 1), (2, 3)]
    assert ctc.align(np.log(probs[:1]), [1, 1]) is None


def _fake_model(sequence: str, frames_per_char: int = 3):
    """Log probabilities that spell ``sequence`` (letters, "|" for spaces) with blanks between."""
    vocab = {"<pad>": 0, "|": 1}
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ'":
        vocab[c] = len(vocab)
    frames = []
    for c in sequence:
        frames += [vocab[c]] * frames_per_char + [0]
    probs = np.full((len(frames) + 10, len(vocab)), 0.01)
    for i, token in enumerate(frames):
        probs[i + 5, token] = 0.95
    probs[:5, 0] = 0.95
    probs[len(frames) + 5:, 0] = 0.95
    probs /= probs.sum(1, keepdims=True)

    def token(c):
        return vocab["|"] if c == " " else vocab.get(c.upper())

    return np.log(probs), token


def test_lines_align_with_and_without_line_timing():
    log_probs, token = _fake_model("HI|YOU|BYE")
    whole = align.align_lines(["Hi you!", "Bye"], [None, None], log_probs, token, 0, 0.02)
    assert [c.index for c in whole[0]] == [0, 1, 3, 4, 5]
    assert [c.index for c in whole[1]] == [0, 1, 2]
    assert whole[0][0].start == pytest.approx(5 * 0.02)
    windowed = align.align_lines(["Hi you!", "Bye"], [0.0, 0.4], log_probs, token, 0, 0.02)
    assert [c.index for c in windowed[1]] == [0, 1, 2]


def test_timing_lines_hold_no_words_and_flag_mismatches():
    chars = [CharTime(i, 1 + i * 0.1, 1 + i * 0.1 + 0.08, 0.9) for i in range(11)]
    line = timing.syllable_line("Hello world", chars, 1.0, 3.0, syllables=lambda s: ["Hel", "lo ", "world"])
    assert line["digest"] == text.digest("Hello world")
    assert [s["length"] for s in line["syllables"]] == [3, 3, 5]
    assert [s["start"] for s in line["syllables"]] == [1.0, 1.3, 1.6]
    assert line["syllables"][0]["end"] == 1.3
    assert line["syllables"][-1]["end"] == pytest.approx(2.08)
    assert "flag" not in line
    weak = [CharTime(c.index, c.start, c.end, 0.1) for c in chars]
    assert timing.syllable_line("Hello world", weak, 1.0, 3.0)["flag"] == "mismatch"
    assert timing.syllable_line("Hello world", chars, 5.0, 8.0)["flag"] == "drift"
    # Nothing aligned: spread over the line's time.
    spread = timing.syllable_line("Hello world", [], 10.0, 12.0, syllables=lambda s: ["Hel", "lo ", "world"])
    assert spread["syllables"][0]["start"] == 10.0 and spread["syllables"][-1]["end"] == pytest.approx(12.0)
    assert spread["flag"] == "mismatch"
    instrumental = timing.syllable_line("", [], 20.0, 30.0)
    assert instrumental == {"digest": "", "start": 20.0, "end": 30.0, "syllables": []}


def test_the_document_and_its_cache_file_match_staffkit():
    recording = Recording(title="Hello", artist="Someone", isrc="us-abc-26-00001", spotify_track_ids=["abc"])
    assert recording.key == "isrc:USABC2600001"
    assert Recording(title="song!", artist="ARTIST", album="album").key == Recording(title="Song", artist="Artist",
                                                                                 album="Album").key
    works = [WorkLink.parse("title=A,kind=medley,start=0,end=105"), WorkLink.parse("title=B,kind=medley,start=110")]
    doc = timing.document(recording, works, ["Hello world"], [], "test/1")
    assert doc["format"] == "velvet-syllables/1"
    assert doc["recording"] == {"title": "Hello", "artist": "Someone", "isrc": "us-abc-26-00001", "spotifyTrackIds": ["abc"]}
    assert doc["works"][0] == {"work": {"title": "A"}, "kind": "medley", "start": 0.0, "end": 105.0}
    assert doc["works"][1] == {"work": {"title": "B"}, "kind": "medley", "start": 110.0}
    assert doc["lyricVersion"] == text.lyric_version(["Hello world"])
    name = timing.file_name(recording, ["Hello world"], "test/1")
    assert len(name) == 29 and name.endswith(".json")
    with pytest.raises(ValueError):
        WorkLink.parse("title=A,kind=karaoke")


def test_ttml_has_the_words_only_for_matching_lines():
    chars = [CharTime(i, 1 + i * 0.1, 1 + i * 0.1 + 0.08, 0.9) for i in range(11)]
    line = timing.syllable_line("Hello world", chars, 1.0, 3.0, syllables=lambda s: ["Hel", "lo ", "world"])
    ttml = timing.ttml(["Hello world"], [line], "Hello", "Someone & co")
    assert '<span begin="00:00:01.000" end="00:00:01.300">Hel</span>' in ttml
    assert '>lo</span> <span' in ttml
    assert "Someone &amp; co" in ttml
    assert "<p " not in timing.ttml(["Other words"], [line])


def test_lyric_sources(tmp_path: Path):
    lrc = "[ar:Someone]\n[ti:A Song]\n[offset:+500]\n[00:12.50]First line\n[00:20.00][01:05.25]Chorus line\n[00:30:10]\n"
    assert lyrics.parse_lrc(lrc) == [(12.0, "First line"), (19.5, "Chorus line"), (29.6, ""), (64.75, "Chorus line")]
    folder = tmp_path / "Lyrics"
    folder.mkdir()
    (folder / "Idina Menzel - Defying Gravity.lrc").write_text("[00:01.00]Something is shining inside me\n")
    found = lyrics.from_folder(folder, "Defying gravity", "idina menzel", [])
    assert found and found.venue_owned and found.times == [1.0]
    (folder / "4uLU6hMCjMI75M1A2tKUQC.ttml").write_text(
        '<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p begin="00:02.500">Kiss <span>me</span></p></div></body></tt>')
    by_id = lyrics.from_folder(folder, "Other", None, ["4uLU6hMCjMI75M1A2tKUQC"])
    assert by_id and by_id.lines == ["Kiss me"] and by_id.times == [2.5]
    assert lyrics.from_folder(folder, "Missing", None, []) is None
    assert lyrics.from_musixmatch("Song", None, None, key="") is None


def test_musicbrainz_rows_become_work_links():
    rows = [("w1", "Bring Him Home", None, "medley"), ("w1", "Bring Him Home", "T-1", None),
            ("w2", "Empty Chairs", None, "medley"), ("w3", "Hallelujah", "T-3", "cover"), ("w4", "Live One", None, "live"),
            ("w5", "Plain", None, None)]
    links = identity.works_from_rows(rows)
    assert [(l.title, l.kind, l.iswc) for l in links] == [
        ("Bring Him Home", "medley", "T-1"), ("Empty Chairs", "medley", None), ("Hallelujah", "cover", "T-3"),
        ("Live One", "variant", None), ("Plain", "original", None)]


def test_fingerprint_similarity_survives_a_shift_and_a_few_bits():
    rng = np.random.default_rng(7)
    a = [int(v) for v in rng.integers(0, 2**32, 200, dtype=np.uint64)]
    b = a[5:]
    b[10] ^= 0b111
    assert identity.similarity(a, b) > 0.99
    other = [int(v) for v in rng.integers(0, 2**32, 200, dtype=np.uint64)]
    assert identity.similarity(a, other) < 0.6


def test_cli_explains_missing_lyrics(tmp_path: Path, capsys, monkeypatch):
    from velvet_align import cli

    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    audio = tmp_path / "song.m4a"
    audio.write_bytes(b"")
    code = cli.main(["--audio", str(audio), "--title", "Nothing", "--lyrics-folder", str(tmp_path),
                     "--out", str(tmp_path / "Timing")])
    assert code == 3
    assert "No lyrics" in capsys.readouterr().err


def test_a_lines_last_word_stays_out_of_the_next_line():
    # "ME" is sung only at the very end, in the next line's time: with line timing, the first line may not reach it.
    log_probs, token = _fake_model("ME|HI|ME")
    lines = align.align_lines(["Me hi", "Me"], [0.0, 0.25], log_probs, token, 0, 0.02)
    assert lines[0][-1].end <= 0.25 + align.OVERRUN_SECONDS + 0.0001
    assert lines[1][0].start >= lines[0][-1].end
