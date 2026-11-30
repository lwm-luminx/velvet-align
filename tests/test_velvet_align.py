"""velvet-align without the models: text rules in step with StaffKit, the CTC aligner on made-up probabilities, the
timing file's shape, the lyric sources and the MusicBrainz mapping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from velvet_align import align, ctc, identity, lyrics, text, timing
from velvet_align.timing import CharTime, Recording, WorkLink


# The same digest rule as StaffKit's LyricTimingDigest and the API's LyricTiming.line_hash.
@pytest.mark.parametrize("line,expected", [
    ("Don't wait for me, Josephine!", "6697a48061005014"),
    ("  Something is shining inside me ", "c2537f7011bdcb4a"),
    ("Café — ½ 12", "ca454435266513e9"),
    ("", "e3b0c44298fc1c14"),
])
def test_digests_match_staffkit_and_the_api(line, expected):
    assert text.digest(line) == expected


# The same spelling rules as StaffKit's Syllabifier.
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
                     "--out", str(tmp_path / "Timing"), "--no-audiencekit"])
    assert code == 3
    assert "No lyrics" in capsys.readouterr().err


def test_a_lines_last_word_stays_out_of_the_next_line():
    # "ME" is sung only at the very end, in the next line's time: with line timing, the first line may not reach it.
    log_probs, token = _fake_model("ME|HI|ME")
    lines = align.align_lines(["Me hi", "Me"], [0.0, 0.25], log_probs, token, 0, 0.02)
    assert lines[0][-1].end <= 0.25 + align.OVERRUN_SECONDS + 0.0001
    assert lines[1][0].start >= lines[0][-1].end


def test_a_playlist_finds_its_songs_in_a_folder(tmp_path: Path):
    from velvet_align import batch

    folder = tmp_path / "Set"
    (folder / "disc 2").mkdir(parents=True)
    for name in ["01 - Idina Menzel - Defying Gravity.m4a", "disc 2/Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac",
                 "Kristin Chenoweth - Popular (Remastered 2011).mp3", ".hidden.m4a", "cover.jpg"]:
        (folder / name).write_bytes(b"")
    files = batch.audio_files(folder)
    assert [f.name for f in files] == ["01 - Idina Menzel - Defying Gravity.m4a",
                                       "Kristin Chenoweth - Popular (Remastered 2011).mp3",
                                       "Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac"]

    playlist = tmp_path / "night.csv"
    playlist.write_text(
        "Track URI,Track Name,Artist Name(s),ISRC\n"
        "spotify:track:0aaaaaaaaaaaaaaaaaaaaa,Defying Gravity,\"Idina Menzel, Kristin Chenoweth\",\n"
        "spotify:track:4uLU6hMCjMI75M1A2tKUQC,Bring Him Home,Colm Wilkinson,\n"
        "spotify:track:1bbbbbbbbbbbbbbbbbbbbb,Popular,Kristin Chenoweth,\n"
        "spotify:track:0aaaaaaaaaaaaaaaaaaaaa,Defying Gravity,Idina Menzel,\n"
        "spotify:track:2ccccccccccccccccccccc,On My Own,Lea Salonga,USUM70000001\n", encoding="utf-8")
    tracks = batch.read_playlist(playlist)
    assert tracks[0] == batch.Track("Defying Gravity", "Idina Menzel", "0aaaaaaaaaaaaaaaaaaaaa", None)
    songs, missing = batch.match(tracks, files)
    # The playlist's order and names; Defying Gravity once though it's listed twice; the Spotify ID in a file name
    # matches whatever the file is called.
    assert [(s.audio.name, s.title, s.spotify_track_ids) for s in songs] == [
        ("01 - Idina Menzel - Defying Gravity.m4a", "Defying Gravity", ["0aaaaaaaaaaaaaaaaaaaaa"]),
        ("Les Mis - 4uLU6hMCjMI75M1A2tKUQC.flac", "Bring Him Home", ["4uLU6hMCjMI75M1A2tKUQC"]),
        ("Kristin Chenoweth - Popular (Remastered 2011).mp3", "Popular", ["1bbbbbbbbbbbbbbbbbbbbb"]),
    ]
    assert [t.title for t in missing] == ["On My Own"]
    out = tmp_path / "missing.csv"
    batch.write_missing(out, missing)
    assert out.read_text(encoding="utf-8").splitlines()[1] == "2ccccccccccccccccccccc,On My Own,Lea Salonga,USUM70000001"


def test_playlists_read_json_and_links(tmp_path: Path):
    from velvet_align import batch

    listed = tmp_path / "list.json"
    listed.write_text(json.dumps({"entries": [
        {"mediaItem": {"title": "Popular", "artist": "Kristin Chenoweth", "spotifyTrackId": "1bbbbbbbbbbbbbbbbbbbbb"}},
        {"track": {"name": "Bring Him Home", "artists": [{"name": "Colm Wilkinson"}], "id": "4uLU6hMCjMI75M1A2tKUQC",
                   "external_ids": {"isrc": "GBAYE8700001"}}},
    ]}), encoding="utf-8")
    assert batch.read_playlist(listed) == [
        batch.Track("Popular", "Kristin Chenoweth", "1bbbbbbbbbbbbbbbbbbbbb", None),
        batch.Track("Bring Him Home", "Colm Wilkinson", "4uLU6hMCjMI75M1A2tKUQC", "GBAYE8700001"),
    ]
    links = tmp_path / "links.txt"
    links.write_text("https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC?si=abc\nnot a track\n", encoding="utf-8")
    assert batch.read_playlist(links) == [batch.Track(spotify_track_id="4uLU6hMCjMI75M1A2tKUQC")]


def test_batch_skips_timed_songs_and_lists_the_rest(tmp_path: Path, capsys, monkeypatch):
    from velvet_align import cli

    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "model_name", lambda separate: "test-model")
    folder, lyrics_folder, out = tmp_path / "Set", tmp_path / "Lyrics", tmp_path / "Timing"
    for path in (folder, lyrics_folder, out):
        path.mkdir()
    (folder / "Idina Menzel - Defying Gravity.m4a").write_bytes(b"")
    (folder / "Nobody - Wordless.m4a").write_bytes(b"")
    (folder / "Lea Salonga - On My Own.m4a").write_bytes(b"")
    (lyrics_folder / "Idina Menzel - Defying Gravity.lrc").write_text("[00:12.50]Something is shining inside me\n")
    (lyrics_folder / "On My Own.txt").write_text("On my own\n")
    # On My Own is already timed with these words and this model.
    recording = timing.Recording(title="On My Own", artist="Lea Salonga")
    (out / timing.file_name(recording, ["On my own"], "test-model")).write_text("{}")

    aligned = []

    def fake_lines(self, job):
        aligned.append(job.recording.title)
        return [timing.syllable_line(job.words.lines[0], [], job.words.times[0], None)]

    monkeypatch.setattr(cli.Aligner, "lines", fake_lines)
    args = ["--folder", str(folder), "--lyrics-folder", str(lyrics_folder), "--out", str(out), "--no-audiencekit"]
    assert cli.main(args + ["--dry-run"]) == 0
    assert aligned == []
    assert "to time: Idina Menzel - Defying Gravity" in capsys.readouterr().out

    assert cli.main(args) == 0
    assert aligned == ["Defying Gravity"]
    report = capsys.readouterr().out
    assert "timed 1, already timed 1, no lyrics 1" in report
    assert "no lyrics: Nobody - Wordless" in report
    assert len(list(out.glob("*.json"))) == 2
    # A venue's LRC is its own words, so the TTML copy is kept beside the timing.
    assert len(list(out.glob("*.ttml"))) == 1

    assert cli.main(args) == 0
    assert aligned == ["Defying Gravity"]


def test_batch_refuses_one_song_flags(tmp_path: Path, capsys):
    from velvet_align import cli

    assert cli.main(["--folder", str(tmp_path), "--title", "Popular"]) == 2
    assert cli.main(["--audio", str(tmp_path / "a.m4a"), "--dry-run"]) == 2


def test_words_come_through_velvet_display_when_nothing_else_has_them(tmp_path: Path, capsys, monkeypatch):
    from velvet_align import cli, proxy

    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "model_name", lambda separate: "test-model")
    monkeypatch.setattr(cli.Aligner, "lines", lambda self, job: [
        timing.syllable_line(line, [], time, None) for line, time in zip(job.words.lines, job.words.times)])
    folder, out = tmp_path / "Set", tmp_path / "Timing"
    folder.mkdir()
    (folder / "Idina Menzel - Defying Gravity.m4a").write_bytes(b"")
    (folder / "Nobody - Wordless.m4a").write_bytes(b"")
    requests, cache = cli.default_folder("Lyrics Requests"), cli.default_folder("Lyrics Cache")

    # Velvet Display answers while velvet-align waits: synced words for one song, none for the other.
    def answer(self, timeout, stall=120.0, poll=10.0):
        cache.mkdir(parents=True, exist_ok=True)
        for request in requests.glob("*.json"):
            song = json.loads(request.read_text())
            if song["title"] == "Defying Gravity":
                assert song["artist"] == "Idina Menzel"
                (cache / f"{request.stem}.lrc").write_text("[00:12.50]Something is shining inside me\n")
            else:
                (cache / f"{request.stem}.none").write_text("")
            request.unlink()

    monkeypatch.setattr(proxy.Proxy, "wait", answer)
    args = ["--folder", str(folder), "--out", str(out), "--lyrics-folder", str(tmp_path / "Lyrics")]
    assert cli.main(args + ["--dry-run"]) == 0
    assert "words asked for" in capsys.readouterr().out
    assert len(list(requests.glob("*.json"))) == 2

    assert cli.main(args) == 0
    report = capsys.readouterr().out
    assert "timed 1" in report and "no lyrics: Nobody - Wordless" in report
    timed = json.loads(next(out.glob("*.json")).read_text())
    assert timed["lines"][0]["start"] == 12.5
    assert not list(requests.glob("*.json"))


def test_a_cached_answer_is_used_without_asking_again(tmp_path: Path):
    from velvet_align.proxy import Proxy, key

    recording = timing.Recording(title="On My Own", artist="Lea Salonga")
    asker = Proxy(tmp_path / "Requests", tmp_path / "Cache")
    assert asker.cached(recording) is None
    assert asker.request(recording) and asker.pending() == 1
    (tmp_path / "Cache").mkdir()
    (tmp_path / "Cache" / f"{key(recording)}.txt").write_text("First word line\nSecond word line\n")
    words = asker.cached(recording)
    assert words.lines == ["First word line", "Second word line"] and words.source == "audiencekit"


def test_a_song_marked_as_badly_timed_is_timed_again_the_other_way(tmp_path: Path, capsys, monkeypatch):
    from velvet_align import cli

    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "model_name", lambda separate: "test-model" + (" htdemucs" if separate else ""))
    folder, lyrics_folder, out = tmp_path / "Set", tmp_path / "Lyrics", tmp_path / "Timing"
    for path in (folder, lyrics_folder, out):
        path.mkdir()
    (folder / "Some Singer - Placeholder Song.m4a").write_bytes(b"")
    (lyrics_folder / "Some Singer - Placeholder Song.lrc").write_text("[00:12.50]First placeholder line\n")
    separations = []

    def fake_lines(self, job):
        separations.append(job.separate)
        return [timing.syllable_line(job.words.lines[0], [], job.words.times[0], None)]

    monkeypatch.setattr(cli.Aligner, "lines", fake_lines)
    args = ["--folder", str(folder), "--lyrics-folder", str(lyrics_folder), "--out", str(out), "--no-audiencekit"]
    assert cli.main(args) == 0
    assert separations == [None]
    [timed] = out.glob("*.json")

    # Velvet Display's Bad Timing: the timing moves to Rejected and a request names the model that made it.
    (out / "Rejected").mkdir()
    timed.rename(out / "Rejected" / timed.name)
    (out / "Redo").mkdir()
    request = out / "Redo" / "placeholder.json"
    request.write_text(json.dumps({"recording": {"title": "Placeholder Song", "artist": "Some Singer"},
                                   "model": "test-model htdemucs", "lines": False}))
    capsys.readouterr()
    assert cli.main(args) == 0
    assert separations == [None, False]
    assert "Timed again against the whole mix" in capsys.readouterr().out + capsys.readouterr().err
    assert not request.exists()
    [again] = out.glob("*.json")
    assert json.loads(again.read_text())["model"] == "test-model"

    # Done: the next run leaves it alone.
    assert cli.main(args) == 0
    assert separations == [None, False]


def test_redo_requests_match_by_any_id_and_flip_the_separation(tmp_path: Path):
    from velvet_align import redo

    (tmp_path / "Redo").mkdir()
    (tmp_path / "Redo" / "a.json").write_text(json.dumps(
        {"recording": {"title": "X", "spotifyTrackIds": ["4cOdK2wGLETKBW3PvgPWqT"], "isrc": "GB-AHT-03-00412"},
         "model": "velvet-align/1 wav2vec2"}))
    (tmp_path / "Redo" / "broken.json").write_text("{")
    [request] = redo.requests(tmp_path)
    assert request.matches(timing.Recording(title="Other", isrc="GBAHT0300412"))
    assert request.matches(timing.Recording(title="Other", spotify_track_ids=["4cOdK2wGLETKBW3PvgPWqT"]))
    assert not request.matches(timing.Recording(title="Other", artist="Someone"))
    assert request.separate(default=False, separator="htdemucs") is True
    assert redo.find(tmp_path, timing.Recording(title="Y")) is None


def test_the_agent_times_velvet_displays_jobs_and_reports_progress(tmp_path: Path):
    from velvet_align import agent

    jobs, out, music = tmp_path / "Timing Jobs", tmp_path / "Timing", tmp_path / "Music"
    for path in (jobs, out, music):
        path.mkdir()
    (jobs / "abc.json").write_text(json.dumps({"id": "abc", "folder": str(music), "at": 1}))
    seen = []

    def run_folder(folder, playlist, force, progress):
        seen.append(folder)
        progress(1, 2, "Some Singer - Placeholder Song", None)
        status = json.loads((jobs / "abc.status.json").read_text())
        assert status["state"] == "running" and status["song"] == "Some Singer - Placeholder Song"
        progress(1, 2, "Some Singer - Placeholder Song", "timed")
        progress(2, 2, "Nobody - Wordless", "no lyrics")
        return 0

    assert agent.tick(jobs, out, run_folder)
    status = json.loads((jobs / "abc.status.json").read_text())
    assert status["state"] == "done" and status["counts"] == {"timed": 1, "no lyrics": 1} and status["total"] == 2
    assert json.loads((jobs / "agent.json").read_text())["version"]
    assert agent.folders(jobs) == [str(music)]
    # Done jobs aren't run again, and with nothing to redo the agent rests.
    assert not agent.tick(jobs, out, run_folder)
    assert seen == [music]

    # A song marked as badly timed sends the agent through the folders it knows again.
    (out / "Redo").mkdir()
    request = out / "Redo" / "song.json"
    request.write_text(json.dumps({"recording": {"title": "Placeholder Song"}, "model": "m"}))

    def redo_folder(folder, playlist, force, progress):
        seen.append(folder)
        request.unlink()
        return 0

    assert agent.tick(jobs, out, redo_folder)
    assert seen == [music, music]
    assert json.loads((jobs / "redo.status.json").read_text())["state"] == "done"


def test_the_agent_marks_a_missing_folder_failed_and_installs_a_launch_agent(tmp_path: Path, monkeypatch):
    from velvet_align import agent

    jobs = tmp_path / "Timing Jobs"
    jobs.mkdir()
    (jobs / "gone.json").write_text(json.dumps({"folder": str(tmp_path / "nowhere")}))
    assert agent.tick(jobs, tmp_path / "Timing", lambda *a: 0)
    assert json.loads((jobs / "gone.status.json").read_text())["state"] == "failed"

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(agent.Path, "home", lambda: tmp_path)
    calls = []
    path = agent.install(python="/usr/bin/python3", launchctl=calls.append)
    import plistlib

    plist = plistlib.loads(path.read_bytes())
    assert plist["ProgramArguments"] == ["/usr/bin/python3", "-m", "velvet_align.cli", "--watch"]
    assert [c[1] for c in calls] == ["bootout", "bootstrap"]
