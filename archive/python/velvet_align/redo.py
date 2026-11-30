"""Songs a venue marked as badly timed (Velvet Display's Bad Timing): requests in the Timing folder's Redo folder,
one JSON file a song, ``{"recording": {title, artist, spotifyTrackIds, musicbrainzRecordingId, isrc}, "model": the
model whose timing was bad, "lines": whether the line times were off too, "at": when}``.

Velvet Display moves the bad timing file into ``Timing/Rejected``, so the next run times the song again. To keep it
from making the same timing, that run uses another way: the other separation setting than the bad one's (the whole
mix when the vocal stem misled it, the vocal stem when the mix did). The request goes once the new timing is written."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .lyrics import _normalized_name
from .timing import Recording


@dataclass
class Request:
    path: Path
    title: str
    artist: str | None
    spotify_track_ids: list[str]
    mbid: str | None
    isrc: str | None
    model: str | None
    lines: bool

    def matches(self, recording: Recording) -> bool:
        if self.mbid and recording.musicbrainz_recording_id and \
                self.mbid.lower() == recording.musicbrainz_recording_id.lower():
            return True
        if self.isrc and recording.isrc and _code(self.isrc) == _code(recording.isrc):
            return True
        if set(self.spotify_track_ids) & set(recording.spotify_track_ids):
            return True
        return bool(self.title) and _normalized_name(f"{self.artist or ''} - {self.title}") == \
            _normalized_name(f"{recording.artist or ''} - {recording.title}")

    def separate(self, default: bool, separator: str) -> bool:
        """The separation setting to time it with: the other one than the bad timing's model used."""
        if not self.model:
            return not default
        return separator not in self.model.split()

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


def _code(isrc: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", isrc.upper())


def requests(out: Path) -> list[Request]:
    """The Redo folder's requests, oldest first; unreadable ones are left alone."""
    folder = out / "Redo"
    found = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        recording = data.get("recording") or {}
        found.append(Request(path, title=recording.get("title") or "", artist=recording.get("artist"),
                             spotify_track_ids=[str(i) for i in recording.get("spotifyTrackIds") or []],
                             mbid=recording.get("musicbrainzRecordingId"), isrc=recording.get("isrc"),
                             model=data.get("model"), lines=bool(data.get("lines"))))
    return found


def find(out: Path, recording: Recording) -> Request | None:
    return next((request for request in requests(out) if request.matches(recording)), None)
