"""velvet-align: times a song's lyrics syllable by syllable from an audio file the venue owns, on this Mac, and writes
the Velvet JSON timing file into Velvet Display's Timing folder (setup shows the command with the folders filled in).

    velvet-align --audio "Defying Gravity.m4a" --title "Defying Gravity" --artist "Idina Menzel" \\
        --lyrics-folder ".../Velvet Display/Lyrics" --out ".../Velvet Display/Timing"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, identity, lyrics as lyric_sources, text, timing

# The Mac App Store build of Velvet Display keeps its folders in its container.
CONTAINER = Path.home() / "Library/Containers/com.audiencekit.Velvet/Data/Library/Application Support/Velvet Display"
PLAIN = Path.home() / "Library/Application Support/Velvet Display"


def default_folder(name: str) -> Path:
    base = CONTAINER if CONTAINER.exists() else PLAIN
    return base / name


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="velvet-align", description=__doc__.split("\n\n")[0])
    p.add_argument("--audio", type=Path, required=True, help="the song, from a file the venue owns")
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
    p.add_argument("--musicbrainz-dsn", help="a local MusicBrainz mirror (postgres), for the recording's works")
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


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not args.audio.is_file():
        print(f"No audio file at {args.audio}", file=sys.stderr)
        return 2
    recording = timing.Recording(title=args.title or "", artist=args.artist, album=args.album, isrc=args.isrc,
                                 musicbrainz_recording_id=args.mbid,
                                 spotify_track_ids=[s.replace("spotify:track:", "") for s in args.spotify_track])
    identity.read_tags(args.audio, recording)
    if not recording.title:
        recording.title = args.audio.stem
    recording.fingerprint, duration = identity.fingerprint(args.audio)
    if recording.duration is None and duration:
        recording.duration = float(duration)
    works = [timing.WorkLink.parse(spec) for spec in args.work]
    if args.musicbrainz_dsn and not works:
        try:
            works = identity.musicbrainz_lookup(args.musicbrainz_dsn, recording)
        except Exception as error:  # the mirror is optional
            print(f"MusicBrainz mirror: {error}", file=sys.stderr)

    words = None
    if args.lyrics:
        words = lyric_sources.from_file(args.lyrics)
    if words is None:
        folder = args.lyrics_folder or default_folder("Lyrics")
        words = lyric_sources.from_folder(folder, recording.title, recording.artist, recording.spotify_track_ids)
    if words is None:
        words = lyric_sources.from_musixmatch(recording.title, recording.artist, recording.duration, args.musixmatch_key)
    if words is None or not words.lines:
        print("No lyrics: give --lyrics, put the venue's file in the Lyrics folder, or set MUSIXMATCH_API_KEY.",
              file=sys.stderr)
        return 3
    for work in works:
        work.lyrics = work.lyrics or f"{words.source}:{text.lyric_version(words.lines)}"

    separate = not args.no_separate
    model = model_name(separate)
    out = args.out or default_folder("Timing")
    out.mkdir(parents=True, exist_ok=True)
    target = out / timing.file_name(recording, words.lines, model)
    if target.exists() and not args.force:
        print(f"Already timed: {target}")
        return 0

    from . import align, audio

    on = audio.device(args.device)
    print(f"{'Separating and aligning' if separate else 'Aligning'} on {on}…", file=sys.stderr)
    samples = audio.vocals(args.audio, on) if separate else audio.mixed(args.audio)
    characters = audio.Characters(on)
    log_probs = characters.log_probs(samples)
    aligned = align.align_lines(words.lines, words.times, log_probs, characters.token, characters.blank,
                                audio.FRAME_SECONDS)
    lines = []
    for i, (line, chars) in enumerate(zip(words.lines, aligned)):
        following = next((words.times[j] for j in range(i + 1, len(words.times)) if words.times[j] is not None), None)
        lines.append(timing.syllable_line(line, chars, words.times[i], following))
    document = timing.document(recording, works, words.lines, lines, model)
    target.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    if words.venue_owned:
        target.with_suffix(".ttml").write_text(
            timing.ttml(words.lines, lines, recording.title, recording.artist), encoding="utf-8")
    flagged = sum(1 for line in lines if line.get("flag"))
    print(f"Timed {sum(1 for line in lines if line['syllables'])} lines"
          + (f", {flagged} flagged to check" if flagged else "") + f": {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
