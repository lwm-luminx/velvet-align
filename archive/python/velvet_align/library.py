"""What a sweep of a music library already knows about each file (``.velvet-align/library.json`` in the Timing
folder), so running ``velvet-align --folder`` again over thousands of songs only works on what's new: a file that was
timed (and whose timing file is still there) is skipped without fetching its words again, MusicBrainz is asked about
each file once, and a file with no lyrics is tried again only after a week. A file is known by its path, size and
modification time: replacing it starts over."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from .timing import Recording, WorkLink

RETRY_NO_LYRICS = 7 * 24 * 3600
_IDENTITY = ("title", "artist", "isrc", "musicbrainz_recording_id", "spotify_track_ids")


class Library:
    def __init__(self, timing_folder: Path):
        self.path = timing_folder / ".velvet-align" / "library.json"
        try:
            self.entries: dict[str, dict] = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.entries = {}

    @staticmethod
    def _stamp(audio: Path) -> list:
        stat = audio.stat()
        return [stat.st_size, int(stat.st_mtime)]

    def entry(self, audio: Path) -> dict | None:
        """What's known of this file, if it hasn't changed since."""
        entry = self.entries.get(str(audio.resolve()))
        try:
            return entry if entry and entry.get("stamp") == self._stamp(audio) else None
        except OSError:
            return None

    def update(self, audio: Path, **values) -> None:
        key = str(audio.resolve())
        entry = self.entry(audio) or {"stamp": self._stamp(audio)}
        entry.update(values)
        self.entries[key] = entry

    def skip(self, audio: Path, out: Path, identify: bool = True) -> str | None:
        """Why this file needs no work this time: already timed (its timing file still in ``out``, and MusicBrainz
        already asked when ``identify``), or no lyrics a little while ago; None when it does. A song timed while
        MusicBrainz couldn't be reached is looked at again, so its timing takes the MBID (``cli.relabel``)."""
        entry = self.entry(audio)
        if not entry:
            return None
        if entry.get("timed") and (out / entry["timed"]).exists() and (not identify or "musicbrainz" in entry):
            return "already timed"
        if entry.get("no_lyrics") and time.time() - entry["no_lyrics"] < RETRY_NO_LYRICS:
            return "no lyrics"
        return None

    def identity(self, audio: Path) -> dict | None:
        """MusicBrainz's answer for the file, when it was asked: {"method", "recording": {...}, "works": [...]}."""
        entry = self.entry(audio)
        return entry.get("musicbrainz") if entry and "musicbrainz" in entry else None

    def remember_identity(self, audio: Path, method: str | None, recording: Recording, works: list[WorkLink]) -> None:
        self.update(audio, musicbrainz={
            "method": method,
            "recording": {key: getattr(recording, key) for key in _IDENTITY if getattr(recording, key)},
            "works": [asdict(work) for work in works],
        })

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".partial")
        partial.write_text(json.dumps(self.entries, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(partial, self.path)


def apply_identity(known: dict, recording: Recording) -> tuple[str | None, list[WorkLink]]:
    """A remembered MusicBrainz answer put back on the recording (what the file's tags didn't already say)."""
    for key, value in (known.get("recording") or {}).items():
        if not getattr(recording, key, None):
            setattr(recording, key, value)
    fields = WorkLink.__dataclass_fields__
    works = [WorkLink(**{k: v for k, v in work.items() if k in fields}) for work in known.get("works") or []]
    return known.get("method"), works
