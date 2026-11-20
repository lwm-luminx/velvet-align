"""velvet-align's MusicBrainz identity and a library sweep: asked once a file, at most once a second, and a song timed
before MusicBrainz knew it keeps its timing under its new identity."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from velvet_align import cli, musicbrainz, timing
from velvet_align.timing import Recording

MBID = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
OTHER = "11111111-2222-3333-4444-555555555555"
WORK = "0e7c5d2c-0000-4000-8000-000000000001"


def recording_reply(mbid: str, length: int = 230000) -> dict:
    return {"id": mbid, "title": "Defying Gravity", "length": length,
            "artist-credit": [{"name": "Idina Menzel", "joinphrase": " & "}, {"name": "Kristin Chenoweth"}],
            "isrcs": ["USDCA0300001"],
            "relations": [{"target-type": "work", "attributes": ["live"],
                           "work": {"id": WORK, "title": "Defying Gravity", "iswcs": ["T-070.137.584-4"]}}]}


class Canned:
    """MusicBrainz answering from a table of paths, noting each request."""

    def __init__(self, replies: dict):
        self.replies = replies
        self.asked: list[tuple[str, dict]] = []

    def __call__(self, path, query):  # set on the class, so not bound to the client
        self.asked.append((path, query))
        return self.replies.get(path)


def test_isrc_picks_the_recording_closest_in_length_and_its_works(monkeypatch):
    canned = Canned({"isrc/USDCA0300001": {"recordings": [{"id": OTHER, "length": 400000},
                                                          {"id": MBID, "length": 231000}]},
                     f"recording/{MBID}": recording_reply(MBID)})
    monkeypatch.setattr(musicbrainz.Client, "get", canned)
    recording = Recording(title="Defying Gravity", isrc="US-DCA-03-00001", duration=230.4)
    method, works = musicbrainz.identify(recording, musicbrainz.Client())
    assert method == "isrc"
    assert recording.musicbrainz_recording_id == MBID
    assert recording.artist == "Idina Menzel & Kristin Chenoweth"
    assert [(w.title, w.kind, w.iswc, w.musicbrainz_work_id) for w in works] == [
        ("Defying Gravity", "variant", "T-070.137.584-4", WORK)]
    assert [path for path, _ in canned.asked] == ["isrc/USDCA0300001", f"recording/{MBID}"]


def test_search_needs_an_artist_a_good_score_and_a_close_length(monkeypatch):
    canned = Canned({"recording": {"recordings": [{"id": OTHER, "score": 100, "length": 300000},
                                                  {"id": MBID, "score": 95, "length": 228000},
                                                  {"id": WORK, "score": 60, "length": 230000}]}})
    monkeypatch.setattr(musicbrainz.Client, "get", canned)
    assert musicbrainz.identify(Recording(title="Defying Gravity", duration=230), musicbrainz.Client()) is None
    assert canned.asked == []

    recording = Recording(title='Defying "Gravity"', artist="Idina Menzel", duration=230)
    method, works = musicbrainz.identify(recording, musicbrainz.Client())
    assert (method, works, recording.musicbrainz_recording_id) == ("search", [], MBID)
    assert canned.asked[0][1]["query"] == 'recording:"Defying \\"Gravity\\"" AND artist:"Idina Menzel"'

    far = Recording(title="Defying Gravity", artist="Idina Menzel", duration=120)
    assert musicbrainz.identify(far, musicbrainz.Client()) is None


@pytest.mark.musicbrainz_web
def test_requests_name_the_tool_ask_for_json_and_wait_a_second(monkeypatch):
    seen, sleeps, clock = [], [], [100.0]

    def urlopen(request, timeout):
        seen.append((request.full_url, request.get_header("User-agent")))
        return io.BytesIO(json.dumps({"recordings": []}).encode())

    monkeypatch.setattr(musicbrainz.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(musicbrainz.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(musicbrainz.time, "sleep", lambda s: (sleeps.append(round(s, 2)), clock.__setitem__(0, clock[0] + s)))
    client = musicbrainz.Client()
    client.by_isrc("USDCA0300001")
    client.by_isrc("USDCA0300001")
    assert seen[0][0] == "https://musicbrainz.org/ws/2/isrc/USDCA0300001?inc=artist-credits&fmt=json"
    assert seen[0][1].startswith("velvet-align/") and "( https://audiencekit.com )" in seen[0][1]
    assert "@" not in seen[0][1]
    assert sleeps == [1.1]

    mirror = musicbrainz.Client("http://mirror.local:5000/ws/2/")
    sleeps.clear()
    mirror.by_isrc("USDCA0300001")
    mirror.by_isrc("USDCA0300001")
    assert sleeps == [] and seen[-1][0].startswith("http://mirror.local:5000/ws/2/isrc/")


def test_a_sweep_asks_once_relabels_old_timings_and_skips_what_it_knows(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "model_name", lambda separate: "test-model")
    folder, lyrics_folder, out = tmp_path / "Music", tmp_path / "Lyrics", tmp_path / "Timing"
    for path in (folder, lyrics_folder, out):
        path.mkdir()
    (folder / "Idina Menzel - Defying Gravity.m4a").write_bytes(b"a")
    (folder / "Lea Salonga - On My Own.m4a").write_bytes(b"b")
    (folder / "Nobody - Wordless.m4a").write_bytes(b"c")
    (lyrics_folder / "Idina Menzel - Defying Gravity.lrc").write_text("[00:12.50]Something is shining inside me\n")
    (lyrics_folder / "On My Own.txt").write_text("On my own\n")
    # On My Own was timed before MusicBrainz knew it, keyed by its name.
    earlier = out / timing.file_name(Recording(title="On My Own", artist="Lea Salonga"), ["On my own"], "test-model")
    earlier.write_text(json.dumps({"format": "velvet-syllables/1", "recording": {"title": "On My Own"},
                                   "lines": [{"t": 1}]}))

    canned = Canned({"recording": {"recordings": [{"id": MBID, "score": 100}]},
                     f"recording/{MBID}": recording_reply(MBID)})
    monkeypatch.setattr(musicbrainz.Client, "get", canned)
    lyric_lookups = []
    real_from_folder = cli.lyric_sources.from_folder
    monkeypatch.setattr(cli.lyric_sources, "from_folder",
                        lambda *a: lyric_lookups.append(a[1]) or real_from_folder(*a))
    aligned = []

    def fake_lines(self, job):
        aligned.append(job.recording.title)
        return [timing.syllable_line(job.words.lines[0], [], job.words.times[0], None)]

    monkeypatch.setattr(cli.Aligner, "lines", fake_lines)
    args = ["--folder", str(folder), "--lyrics-folder", str(lyrics_folder), "--out", str(out),
            "--no-audiencekit"]
    assert cli.main(args) == 0
    assert aligned == ["Defying Gravity"]
    assert "timed 1, already timed 1, no lyrics 1" in capsys.readouterr().out
    # Each file was searched once; the MBID is in every timing file now, the old one renamed for it.
    assert len([path for path, _ in canned.asked if path == "recording"]) == 3
    assert not earlier.exists()
    documents = [json.loads(path.read_text()) for path in out.glob("*.json")]
    assert len(documents) == 2
    assert {d["recording"]["musicbrainzRecordingId"] for d in documents} == {MBID}
    assert next(d for d in documents if d["recording"]["title"] == "On My Own")["lines"] == [{"t": 1}]

    # Again: nothing timed, MusicBrainz not asked, no words looked up.
    canned.asked.clear()
    lyric_lookups.clear()
    assert cli.main(args) == 0
    assert aligned == ["Defying Gravity"]
    assert "already timed 2, no lyrics 1" in capsys.readouterr().out
    assert canned.asked == [] and lyric_lookups == []

    # A file replaced with another starts over.
    (folder / "Lea Salonga - On My Own.m4a").write_bytes(b"a longer file")
    assert cli.main(args) == 0
    assert len(canned.asked) == 2 and lyric_lookups == ["On My Own"]
    capsys.readouterr()


@pytest.mark.musicbrainz_web
def test_a_busy_musicbrainz_is_asked_again_with_growing_pauses(monkeypatch):
    replies, sleeps = [503, 503, 503, 200], []

    def urlopen(request, timeout):
        code = replies.pop(0)
        if code != 200:
            raise musicbrainz.urllib.error.HTTPError(request.full_url, code, "busy", {}, None)
        return io.BytesIO(json.dumps({"recordings": [{"id": MBID}]}).encode())

    monkeypatch.setattr(musicbrainz.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(musicbrainz.time, "sleep", sleeps.append)
    client = musicbrainz.Client("http://mirror.local/ws/2")
    assert client.by_isrc("USDCA0300001") == [{"id": MBID}]
    assert sleeps == [2, 4, 8]

    replies[:] = [503] * 5
    sleeps.clear()
    with pytest.raises(musicbrainz.urllib.error.HTTPError):
        client.by_isrc("USDCA0300001")
    assert sleeps == [2, 4, 8, 16]


def test_spotify_links_on_the_recording_join_its_track_ids(monkeypatch):
    reply = recording_reply(MBID)
    reply["relations"].append({"target-type": "url",
                               "url": {"resource": "https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC"}})
    monkeypatch.setattr(musicbrainz.Client, "get", Canned({f"recording/{MBID}": reply}))
    recording = Recording(title="Defying Gravity", musicbrainz_recording_id=MBID)
    musicbrainz.identify(recording, musicbrainz.Client())
    assert recording.spotify_track_ids == ["4uLU6hMCjMI75M1A2tKUQC"]


def test_a_song_timed_while_musicbrainz_was_down_is_identified_next_time(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.delenv("MUSIXMATCH_API_KEY", raising=False)
    monkeypatch.setattr(cli, "model_name", lambda separate: "test-model")
    folder, lyrics_folder, out = tmp_path / "Music", tmp_path / "Lyrics", tmp_path / "Timing"
    for path in (folder, lyrics_folder, out):
        path.mkdir()
    (folder / "Idina Menzel - Defying Gravity.m4a").write_bytes(b"a")
    (lyrics_folder / "Idina Menzel - Defying Gravity.lrc").write_text("[00:12.50]Something is shining inside me\n")
    monkeypatch.setattr(cli.Aligner, "lines", lambda self, job: [
        timing.syllable_line(job.words.lines[0], [], job.words.times[0], None)])

    def down(path, query):
        raise OSError("503 Service Unavailable")

    monkeypatch.setattr(musicbrainz.Client, "get", down)
    args = ["--folder", str(folder), "--lyrics-folder", str(lyrics_folder), "--out", str(out),
            "--no-audiencekit"]
    assert cli.main(args) == 0
    assert "timed 1" in capsys.readouterr().out
    assert "musicbrainzRecordingId" not in json.loads(next(out.glob("*.json")).read_text())["recording"]

    monkeypatch.setattr(musicbrainz.Client, "get", Canned({"recording": {"recordings": [{"id": MBID, "score": 100}]},
                                                           f"recording/{MBID}": recording_reply(MBID)}))
    assert cli.main(args) == 0
    assert "already timed 1" in capsys.readouterr().out
    documents = [json.loads(path.read_text()) for path in out.glob("*.json")]
    assert [d["recording"]["musicbrainzRecordingId"] for d in documents] == [MBID]
