"""A night's whole set at once (``velvet-align --folder``): the audio files in a folder, or a playlist's tracks matched
to them, so the Mac can time every song before the night instead of one at a time while it plays.

A playlist is a track list file, because the tool doesn't sign in anywhere: a CSV with Exportify's columns ("Track
URI", "Track Name", "Artist Name(s)", "ISRC"), a JSON list of tracks (``spotifyTrackId``, ``title``, ``artist``,
``isrc``; AudienceKit's media playlist entries have these), or plain text with one Spotify track link or ID a line.
Each track takes the folder's file with its Spotify ID in the name, else its ISRC tag, else its artist and title,
else its title alone. Tracks with no file are listed (``--missing`` writes them to a CSV, a shopping list)."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import identity, timing
from .cli import CACHED, FAILED, NO_AUDIO, NO_LYRICS, REQUESTED, TIMED, Song
from .lyrics import _normalized_name

AUDIO_SUFFIXES = {".m4a", ".mp3", ".flac", ".wav", ".aif", ".aiff", ".alac", ".ogg", ".opus", ".caf"}
# A Spotify track ID: 22 base-62 characters, standing alone in a file name or at the end of a link or URI.
SPOTIFY_ID = re.compile(r"(?<![A-Za-z0-9])([A-Za-z0-9]{22})(?![A-Za-z0-9])")
TRACK_NUMBER = re.compile(r"^\s*(?:\d{1,2}[-.])?\d{1,3}\s*(?:[-._)]\s*|\s+)")


@dataclass
class Track:
    title: str | None = None
    artist: str | None = None
    spotify_track_id: str | None = None
    isrc: str | None = None


def audio_files(folder: Path) -> list[Path]:
    """The folder's audio files, its subfolders' too, in name order; hidden files left out."""
    return sorted(path for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
                  and not any(part.startswith(".") for part in path.relative_to(folder).parts))


def spotify_id(value: str | None) -> str | None:
    """The track ID in a Spotify link, URI or bare ID."""
    if not value:
        return None
    value = value.strip()
    if "track" in value:
        value = re.split(r"track[:/]", value)[-1]
    match = SPOTIFY_ID.search(value.split("?")[0])
    return match.group(1) if match else None


def _artist(value) -> str | None:
    """The first artist of a string ("A, B" or "A;B") or a list of names or {"name": ...}."""
    if isinstance(value, list):
        value = value[0] if value else None
        if isinstance(value, dict):
            value = value.get("name")
    if not value:
        return None
    return re.split(r"\s*[,;]\s*", str(value).strip())[0] or None


def read_playlist(path: Path) -> list[Track]:
    content = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _json_tracks(json.loads(content))
    if suffix == ".csv":
        return _csv_tracks(content)
    tracks = []
    for line in content.splitlines():
        found = spotify_id(line)
        if found:
            tracks.append(Track(spotify_track_id=found))
    return tracks


def _csv_tracks(content: str) -> list[Track]:
    rows = list(csv.DictReader(content.splitlines()))

    def pick(row: dict, *names: str) -> str | None:
        lowered = {(key or "").strip().lower(): value for key, value in row.items()}
        for name in names:
            value = lowered.get(name)
            if value and value.strip():
                return value.strip()
        return None

    return [Track(title=pick(row, "track name", "title", "name", "song"),
                  artist=_artist(pick(row, "artist name(s)", "artist", "artists", "artist name")),
                  spotify_track_id=spotify_id(pick(row, "track uri", "spotify id", "spotify_track_id",
                                                   "spotifytrackid", "uri", "id", "url")),
                  isrc=pick(row, "isrc"))
            for row in rows]


def _json_tracks(data) -> list[Track]:
    if isinstance(data, dict):
        data = next((data[key] for key in ("tracks", "entries", "items") if isinstance(data.get(key), list)), [])
    tracks = []
    for entry in data if isinstance(data, list) else []:
        if not isinstance(entry, dict):
            continue
        # A playlist entry may hold its track (Spotify's "track", AudienceKit's "mediaItem").
        entry = entry.get("track") or entry.get("mediaItem") or entry
        external = entry.get("external_ids") or {}
        tracks.append(Track(
            title=entry.get("title") or entry.get("name"),
            artist=_artist(entry.get("artist") or entry.get("artists")),
            spotify_track_id=spotify_id(entry.get("spotifyTrackId") or entry.get("spotify_track_id")
                                        or entry.get("uri") or entry.get("id")),
            isrc=entry.get("isrc") or external.get("isrc")))
    return tracks


def _name_from_stem(stem: str) -> tuple[str | None, str]:
    """(artist, title) from "Artist - Title", without a leading track number or a Spotify ID."""
    stem = SPOTIFY_ID.sub("", stem).strip(" -_")
    stem = TRACK_NUMBER.sub("", stem, count=1).strip()
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip() or None, title.strip()
    return None, stem


def song_from_file(path: Path) -> Song:
    """A song from its file: tags first, then the file name ("Artist - Title", a Spotify ID anywhere in it)."""
    recording = timing.Recording(title="")
    identity.read_tags(path, recording)
    artist, title = _name_from_stem(path.stem)
    found = SPOTIFY_ID.search(path.stem)
    return Song(path, title=recording.title or title, artist=recording.artist or artist, isrc=recording.isrc,
                spotify_track_ids=[found.group(1)] if found else [])


def _loose(title: str) -> str:
    """A title without its "(Remastered 2011)", "[feat. X]" or " - Live" parts, for a looser match."""
    return re.sub(r"\s*[(\[].*?[)\]]|\s+-\s+.*$", "", title).strip()


def match(tracks: list[Track], files: list[Path]) -> tuple[list[Song], list[Track]]:
    """Each track with the folder's file for it, in the playlist's order; and the tracks with no file. A file is used
    once: a playlist that repeats a song times it once."""
    songs_by_file = {file: song_from_file(file) for file in files}
    used: set[Path] = set()
    keyed: dict[str, list[Path]] = {}
    for file, song in songs_by_file.items():
        keys = [f"spotify:{id_}" for id_ in song.spotify_track_ids]
        if song.isrc:
            keys.append("isrc:" + re.sub(r"[^A-Z0-9]", "", song.isrc.upper()))
        if song.title:
            for title in {song.title, _loose(song.title)}:
                if song.artist:
                    keys.append("name:" + _normalized_name(f"{song.artist} - {title}"))
                keys.append("title:" + _normalized_name(title))
        for key in keys:
            keyed.setdefault(key, []).append(file)

    songs, missing = [], []
    for track in tracks:
        keys = []
        if track.spotify_track_id:
            keys.append(f"spotify:{track.spotify_track_id}")
        if track.isrc:
            keys.append("isrc:" + re.sub(r"[^A-Z0-9]", "", track.isrc.upper()))
        if track.title:
            for title in (track.title, _loose(track.title)):
                if track.artist:
                    keys.append("name:" + _normalized_name(f"{track.artist} - {title}"))
            for title in (track.title, _loose(track.title)):
                keys.append("title:" + _normalized_name(title))
        file = next((f for key in keys for f in keyed.get(key, []) if f not in used), None)
        if file is None:
            # Played twice in the playlist: already matched.
            if not any(f in used for key in keys for f in keyed.get(key, [])):
                missing.append(track)
            continue
        used.add(file)
        song = songs_by_file[file]
        ids = list(song.spotify_track_ids)
        if track.spotify_track_id and track.spotify_track_id not in ids:
            ids.append(track.spotify_track_id)
        # The playlist's names are what Spotify (and so the screen) calls the song.
        songs.append(Song(file, title=track.title or song.title, artist=track.artist or song.artist,
                          isrc=track.isrc or song.isrc, spotify_track_ids=ids))
    return songs, missing


def write_missing(path: Path, missing: list[Track]) -> None:
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["Spotify ID", "Title", "Artist", "ISRC"])
        for track in missing:
            writer.writerow([track.spotify_track_id or "", track.title or "", track.artist or "", track.isrc or ""])


def label(item: Song | Track) -> str:
    title = item.title or (item.audio.stem if isinstance(item, Song) else None) or getattr(item, "spotify_track_id", "")
    return f"{item.artist} - {title}" if item.artist else str(title)


def summary(results: dict[str, list[str]], dry_run: bool = False) -> str:
    order = ["to time", TIMED, CACHED, REQUESTED, NO_LYRICS, NO_AUDIO, FAILED]
    counts = ", ".join(f"{outcome} {len(results[outcome])}" for outcome in order if results.get(outcome))
    lines = [("Would time: " if dry_run else "Done: ") + (counts or "nothing to time")]
    for outcome in ["to time", REQUESTED, NO_LYRICS, NO_AUDIO, FAILED]:
        for name in results.get(outcome, []):
            lines.append(f"  {outcome}: {name}")
    return "\n".join(lines)
