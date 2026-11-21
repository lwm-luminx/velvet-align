"""velvet-align: times a song's lyrics syllable by syllable from an audio file the venue owns, on this Mac, and writes
the Velvet JSON timing file into Velvet Display's Timing folder (setup shows the command with the folders filled in).

    velvet-align --audio "Defying Gravity.m4a" --title "Defying Gravity" --artist "Idina Menzel" \\
        --lyrics-folder ".../Velvet Display/Lyrics" --out ".../Velvet Display/Timing"

A night's whole set at once, ahead of the night: every audio file in a folder, or a playlist's tracks matched to the
audio files in a folder (``--playlist``, a CSV or JSON track list), skipping songs already timed:

    velvet-align --folder ~/Music/Tonight --playlist "Sunday Set.csv"
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, identity, lyrics as lyric_sources, musicbrainz, redo, text, timing
from .proxy import Proxy
from .library import Library, apply_identity

# The Mac App Store build of Velvet Display keeps its folders in its container.
CONTAINER = Path.home() / "Library/Containers/com.audiencekit.Velvet/Data/Library/Application Support/Velvet Display"
PLAIN = Path.home() / "Library/Application Support/Velvet Display"


def default_folder(name: str) -> Path:
    base = CONTAINER if CONTAINER.exists() else PLAIN
    return base / name


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="velvet-align", description=__doc__.split("\n\n")[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="the song, from a file the venue owns")
    source.add_argument("--folder", type=Path,
                        help="time every audio file in this folder (and its subfolders), skipping songs already timed")
    source.add_argument("--watch", action="store_true",
                        help="run in the background, timing the folders Velvet Display hands over (its Time These "
                             "Songs button) and songs marked as badly timed")
    source.add_argument("--install-agent", action="store_true",
                        help="start --watch now and at every login (a launchd agent), so Velvet Display can time folders")
    source.add_argument("--uninstall-agent", action="store_true", help="stop and remove that launchd agent")
    p.add_argument("--playlist", type=Path,
                   help="with --folder: only this playlist's tracks, in its order, matched to the folder's files; a "
                        "CSV (Exportify's columns) or JSON track list with Spotify IDs, titles, artists, ISRCs")
    p.add_argument("--missing", type=Path,
                   help="with --playlist: write the tracks that have no audio file in the folder to this CSV")
    p.add_argument("--dry-run", action="store_true",
                   help="with --folder: say what would be timed, without loading the models")
    p.add_argument("--title")
    p.add_argument("--artist")
    p.add_argument("--album")
    p.add_argument("--isrc")
    p.add_argument("--mbid", help="MusicBrainz recording ID")
    p.add_argument("--spotify-track", action="append", default=[], help="a Spotify track ID that plays this recording")
    p.add_argument("--work", action="append", default=[],
                   help="a work the recording sings: title=...,kind=original|cover|variant|medley|mashup,start=s,end=s,iswc=...,mbid=...")
    p.add_argument("--lyrics", type=Path, help="the venue's LRC, TTML or text file")
    p.add_argument("--lyrics-folder", type=Path, default=None,
                   help="Velvet Display's Lyrics folder, to find the venue's file by name")
    p.add_argument("--musixmatch-key", help="defaults to MUSIXMATCH_API_KEY; words from Musixmatch are never kept")
    p.add_argument("--no-audiencekit", action="store_true",
                   help="don't ask AudienceKit (through Velvet Display) for words this Mac has no source for")
    p.add_argument("--musicbrainz-dsn", help="a local MusicBrainz mirror (postgres), for the recording's works")
    p.add_argument("--musicbrainz-server", help="MusicBrainz's web service, or a local mirror's (default "
                                                "musicbrainz.org, at most one request a second)")
    p.add_argument("--no-musicbrainz", action="store_true",
                   help="don't ask MusicBrainz for the recording's ID (it lets Velvet Display share the timing of a "
                        "song with no Spotify track)")
    p.add_argument("--out", type=Path, default=None, help="Velvet Display's Timing folder")
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p.add_argument("--no-separate", action="store_true", help="align against the whole mix, without Demucs")
    p.add_argument("--force", action="store_true", help="re-run even when this timing is cached")
    p.add_argument("--version", action="version", version=f"velvet-align {__version__}")
    return p


def model_name(separate: bool) -> str:
    from . import audio

    parts = [f"velvet-align/{__version__}"]
    if separate:
        parts.append(audio.SEPARATOR)
    parts.append(audio.ACOUSTIC_MODEL.split("/")[-1])
    if text._cmudict() is not None:
        parts.append("cmudict")
    return " ".join(parts)


# What became of one song.
TIMED, CACHED, NO_LYRICS, NO_AUDIO, FAILED = "timed", "already timed", "no lyrics", "no audio", "failed"
# Words asked of AudienceKit through Velvet Display, not here yet.
REQUESTED = "words asked for"


@dataclass
class Song:
    """One song to time: its audio file and what's known of it before its tags are read."""
    audio: Path
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    isrc: str | None = None
    mbid: str | None = None
    spotify_track_ids: list[str] = field(default_factory=list)
    works: list[str] = field(default_factory=list)
    lyrics: Path | None = None


@dataclass
class Job:
    recording: timing.Recording
    works: list[timing.WorkLink]
    words: lyric_sources.Lyrics
    target: Path
    audio: Path
    # A redo of a timing the venue marked as bad: the separation setting to use instead, and the request to clear.
    separate: bool | None = None
    redo: redo.Request | None = None


class Aligner:
    """The models, loaded once for however many songs: a night's set reuses them."""

    def __init__(self, requested: str, separate: bool):
        self.requested = requested
        self.separate = separate
        self.on: str | None = None
        self.characters = None

    def lines(self, job: Job) -> list[dict]:
        from . import align, audio

        if self.on is None:
            self.on = audio.device(self.requested)
            print(f"{'Separating and aligning' if self.separate else 'Aligning'} on {self.on}…", file=sys.stderr)
            self.characters = audio.Characters(self.on)
        separate = self.separate if job.separate is None else job.separate
        samples = audio.vocals(job.audio, self.on) if separate else audio.mixed(job.audio)
        log_probs = self.characters.log_probs(samples)
        words = job.words
        aligned = align.align_lines(words.lines, words.times, log_probs, self.characters.token,
                                    self.characters.blank, audio.FRAME_SECONDS)
        lines = []
        for i, (line, chars) in enumerate(zip(words.lines, aligned)):
            following = next((words.times[j] for j in range(i + 1, len(words.times)) if words.times[j] is not None),
                             None)
            lines.append(timing.syllable_line(line, chars, words.times[i], following))
        return lines


def identify(song: Song, recording: timing.Recording, args: argparse.Namespace,
             library: Library | None) -> list[timing.WorkLink]:
    """The recording's MusicBrainz ID and works from MusicBrainz's web service (asked once per file in a sweep),
    unless a local mirror or ``--no-musicbrainz`` says otherwise."""
    if args.no_musicbrainz or args.musicbrainz_dsn:
        return []
    known = library.identity(song.audio) if library else None
    if known is not None:
        return apply_identity(known, recording)[1]
    client = getattr(args, "musicbrainz_client", None)
    if client is None:
        client = args.musicbrainz_client = musicbrainz.Client(args.musicbrainz_server)
    try:
        found = musicbrainz.identify(recording, client)
    except Exception as error:  # MusicBrainz is optional, and asked again next time
        print(f"MusicBrainz: {error}", file=sys.stderr)
        return []
    method, works = found or (None, [])
    if library:
        library.remember_identity(song.audio, method, recording, works)
    return works


def prepare(song: Song, args: argparse.Namespace, model: str, out: Path, library: Library | None = None) -> Job | str:
    """The song's identity, words and timing file, without the models: a Job to align, or why there's nothing to."""
    recording = timing.Recording(title=song.title or "", artist=song.artist, album=song.album, isrc=song.isrc,
                                 musicbrainz_recording_id=song.mbid,
                                 spotify_track_ids=[s.replace("spotify:track:", "") for s in song.spotify_track_ids])
    identity.read_tags(song.audio, recording)
    if not recording.title:
        recording.title = song.audio.stem
    recording.fingerprint, duration = identity.fingerprint(song.audio)
    if recording.duration is None and duration:
        recording.duration = float(duration)
    works = [timing.WorkLink.parse(spec) for spec in song.works]
    before = copy.copy(recording)
    found_works = identify(song, recording, args, library)
    works = works or found_works
    if args.musicbrainz_dsn and not works:
        try:
            works = identity.musicbrainz_lookup(args.musicbrainz_dsn, recording)
        except Exception as error:  # the mirror is optional
            print(f"MusicBrainz mirror: {error}", file=sys.stderr)

    words = None
    if song.lyrics:
        words = lyric_sources.from_file(song.lyrics)
    if words is None:
        folder = args.lyrics_folder or default_folder("Lyrics")
        words = lyric_sources.from_folder(folder, recording.title, recording.artist, recording.spotify_track_ids)
    if words is None:
        words = lyric_sources.from_musixmatch(recording.title, recording.artist, recording.duration, args.musixmatch_key)
    if words is None and not args.no_audiencekit:
        proxy = Proxy(default_folder("Lyrics Requests"), default_folder("Lyrics Cache"))
        cached = proxy.cached(recording)
        if cached is None and proxy.request(recording):
            return REQUESTED
        words = cached if isinstance(cached, lyric_sources.Lyrics) else None
    if words is None or not words.lines:
        return NO_LYRICS
    for work in works:
        work.lyrics = work.lyrics or f"{words.source}:{text.lyric_version(words.lines)}"
    redone = redo.find(out, recording)
    if redone is not None:
        # The venue marked this song's timing as bad (Velvet Display's Bad Timing): time it the other way.
        from . import audio

        separate = redone.separate(not args.no_separate, audio.SEPARATOR)
        model = model_name(separate)
        return Job(recording, works, words, out / timing.file_name(recording, words.lines, model), song.audio,
                   separate=separate, redo=redone)
    target = out / timing.file_name(recording, words.lines, model)
    if not args.force and not target.exists() and recording.key != before.key:
        relabel(out / timing.file_name(before, words.lines, model), target, recording)
    if target.exists() and not args.force:
        if library:
            library.update(song.audio, timed=target.name)
        return CACHED
    return Job(recording, works, words, target, song.audio)


def relabel(earlier: Path, target: Path, recording: timing.Recording) -> None:
    """A song timed before MusicBrainz knew it keeps its timing: the file takes the recording's new identity (its
    MBID, so Velvet Display can share it) and the name that goes with it, instead of the song being timed again."""
    if not earlier.exists():
        return
    try:
        document = json.loads(earlier.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    known = document.get("recording") or {}
    merged = dict(known, **recording.to_json())
    ids = sorted(set(known.get("spotifyTrackIds") or []) | set(recording.spotify_track_ids))
    if ids:
        merged["spotifyTrackIds"] = ids
    document["recording"] = merged
    target.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    earlier.unlink()
    if earlier.with_suffix(".ttml").exists():
        earlier.with_suffix(".ttml").rename(target.with_suffix(".ttml"))


def write(job: Job, lines: list[dict], model: str) -> str:
    if job.separate is not None:
        model = model_name(job.separate)
    document = timing.document(job.recording, job.works, job.words.lines, lines, model)
    job.target.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    if job.words.venue_owned:
        job.target.with_suffix(".ttml").write_text(
            timing.ttml(job.words.lines, lines, job.recording.title, job.recording.artist), encoding="utf-8")
    if job.redo is not None:
        job.redo.done()
    flagged = sum(1 for line in lines if line.get("flag"))
    return (("Timed again " + ("against the vocal stem" if job.separate else "against the whole mix") + ": "
             if job.redo is not None else "") + f"Timed {sum(1 for line in lines if line['syllables'])} lines"
            + (f", {flagged} flagged to check" if flagged else "") + f": {job.target}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.install_agent or args.uninstall_agent:
        from . import agent

        if args.uninstall_agent:
            agent.uninstall()
            print("Stopped and removed the background aligner.")
        else:
            print(f"The background aligner runs now and at every login ({agent.install()}). Velvet Display's Time "
                  "These Songs button hands it folders; its log is ~/Library/Logs/velvet-align.log.")
        return 0
    if args.watch:
        from . import agent

        agent.watch(default_folder("Timing Jobs"), args.out or default_folder("Timing"), folder_runner(args))
        return 0
    if args.folder is not None:
        return run_batch(args)
    if args.playlist or args.missing or args.dry_run:
        print("--playlist, --missing and --dry-run go with --folder.", file=sys.stderr)
        return 2
    if not args.audio.is_file():
        print(f"No audio file at {args.audio}", file=sys.stderr)
        return 2
    song = Song(args.audio, args.title, args.artist, args.album, args.isrc, args.mbid, list(args.spotify_track),
                list(args.work), args.lyrics)
    separate = not args.no_separate
    model = model_name(separate)
    out = args.out or default_folder("Timing")
    out.mkdir(parents=True, exist_ok=True)
    job = prepare(song, args, model, out)
    if job == REQUESTED:
        print("Asked AudienceKit for the words through Velvet Display (it must be running and signed in): run this "
              "again in a minute.", file=sys.stderr)
        return 3
    if job == NO_LYRICS:
        print("No lyrics: give --lyrics, put the venue's file in the Lyrics folder, or set MUSIXMATCH_API_KEY.",
              file=sys.stderr)
        return 3
    if job == CACHED:
        print(f"Already timed in {out}")
        return 0
    print(write(job, Aligner(args.device, separate).lines(job), model))
    return 0


def folder_runner(args: argparse.Namespace):
    """The background agent's way to time a folder: the batch, with this run's other settings."""

    def run(folder: Path, playlist: Path | None, force: bool, progress) -> int:
        return run_batch(argparse.Namespace(**{**vars(args), "folder": folder, "playlist": playlist,
                                               "force": force or args.force, "missing": None, "dry_run": False,
                                               "watch": False}), progress)

    return run


def run_batch(args: argparse.Namespace, progress=None) -> int:
    """A night's set: every song in the folder, or the playlist's songs found there, one after another with the
    models loaded once. A song that fails is reported and the rest go on."""
    from . import batch

    if not args.folder.is_dir():
        print(f"No folder at {args.folder}", file=sys.stderr)
        return 2
    if any([args.title, args.artist, args.album, args.isrc, args.mbid, args.spotify_track, args.work, args.lyrics]):
        print("--title, --artist, --album, --isrc, --mbid, --spotify-track, --work and --lyrics are for one --audio "
              "file; a folder's songs come from their tags, file names or the playlist.", file=sys.stderr)
        return 2
    files = batch.audio_files(args.folder)
    if args.playlist:
        tracks = batch.read_playlist(args.playlist)
        if not tracks:
            print(f"No tracks in {args.playlist}", file=sys.stderr)
            return 2
        songs, missing = batch.match(tracks, files)
    else:
        songs, missing = [batch.song_from_file(file) for file in files], []
    if args.missing and args.playlist:
        batch.write_missing(args.missing, missing)

    separate = not args.no_separate
    model = model_name(separate)
    out = args.out or default_folder("Timing")
    out.mkdir(parents=True, exist_ok=True)
    aligner = Aligner(args.device, separate)
    library = Library(out)
    results: dict[str, list[str]] = {}
    requested: list[Song] = []

    def one(number: int, song: Song, total: int) -> str:
        name = batch.label(song)
        if progress:
            progress(number, total, name, None)
        try:
            identifying = not (args.no_musicbrainz or args.musicbrainz_dsn)
            skipped = None if args.force else library.skip(song.audio, out, identifying)
            job = skipped or prepare(song, args, model, out, library)
            if isinstance(job, str):
                outcome = job
                if job == NO_LYRICS and not skipped:
                    library.update(song.audio, no_lyrics=int(time.time()))
            elif args.dry_run:
                outcome = "to time"
            else:
                print(f"[{number}/{total}] {name}", file=sys.stderr)
                print(write(job, aligner.lines(job), model))
                library.update(song.audio, timed=job.target.name)
                outcome = TIMED
        except Exception as error:  # one bad file mustn't stop the night's set
            print(f"[{number}/{total}] {name}: {error}", file=sys.stderr)
            outcome = FAILED
        try:
            library.save()
        except OSError as error:
            print(f"Couldn't save what the sweep knows: {error}", file=sys.stderr)
        if progress:
            progress(number, total, name, outcome)
        return outcome

    for number, song in enumerate(songs, 1):
        outcome = one(number, song, len(songs))
        if outcome == REQUESTED:
            requested.append(song)
        else:
            results.setdefault(outcome, []).append(batch.label(song))
    if requested and not args.dry_run:
        # Velvet Display answers the requests while it runs; then the songs whose words came are timed.
        proxy = Proxy(default_folder("Lyrics Requests"), default_folder("Lyrics Cache"))
        print(f"Waiting for AudienceKit's words for {len(requested)} songs, through Velvet Display…", file=sys.stderr)
        proxy.wait(timeout=60 + 3 * len(requested))
        for number, song in enumerate(requested, 1):
            outcome = one(number, song, len(requested))
            results.setdefault(outcome, []).append(batch.label(song))
    else:
        for song in requested:
            results.setdefault(REQUESTED, []).append(batch.label(song))
    for track in missing:
        results.setdefault(NO_AUDIO, []).append(batch.label(track))

    print(batch.summary(results, dry_run=args.dry_run))
    return 1 if results.get(FAILED) else 0


if __name__ == "__main__":
    sys.exit(main())
