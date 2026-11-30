"""Words through AudienceKit, so the Mac needs no Musixmatch key of its own. velvet-align doesn't sign in anywhere;
Velvet Display does. So a song with no words here leaves a request in Velvet Display's ``Lyrics Requests`` folder, Velvet Display fetches its words from AudienceKit
(``Venue.music.lyrics``, which keeps them) and writes them into ``Lyrics Cache``, and the next look (the end of this
run, or the next run) finds them there:

- ``<key>.json`` in Lyrics Requests: the song (title, artist, Spotify track IDs, MBID, ISRC, duration).
- ``<key>.lrc`` (synced) or ``<key>.txt`` (plain words) in Lyrics Cache, or ``<key>.none`` when AudienceKit has none.

The key is the recording's identity (``Recording.key``) hashed, the same on both sides."""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import text
from .lyrics import Lyrics, parse_lrc
from .timing import Recording

# A cached "none" is believed this long, then asked about again.
NONE_FOR = 7 * 24 * 3600


def key(recording: Recording) -> str:
    return text.sha(recording.key, 24)


class Proxy:
    def __init__(self, requests: Path, cache: Path):
        self.requests = requests
        self.cache = cache

    def cached(self, recording: Recording) -> Lyrics | str | None:
        """The cached words; "none" when AudienceKit had none lately; None when nothing is cached."""
        name = key(recording)
        lrc, words, none = (self.cache / f"{name}.{suffix}" for suffix in ("lrc", "txt", "none"))
        if lrc.exists():
            timed = parse_lrc(lrc.read_text(encoding="utf-8"))
            if timed:
                return Lyrics([w for _, w in timed], [t for t, _ in timed], False, "audiencekit")
        if words.exists():
            lines = [line.strip() for line in words.read_text(encoding="utf-8").splitlines() if line.strip()]
            if lines:
                return Lyrics(lines, [None] * len(lines), False, "audiencekit")
        if none.exists() and time.time() - none.stat().st_mtime < NONE_FOR:
            return "none"
        return None

    def request(self, recording: Recording) -> bool:
        """Leaves a request for Velvet Display; False when the folder can't be written."""
        try:
            self.requests.mkdir(parents=True, exist_ok=True)
            body = {"title": recording.title, "artist": recording.artist, "isrc": recording.isrc,
                    "musicbrainzRecordingId": recording.musicbrainz_recording_id,
                    "spotifyTrackIds": recording.spotify_track_ids, "duration": recording.duration}
            target = self.requests / f"{key(recording)}.json"
            partial = target.with_suffix(".partial")
            partial.write_text(json.dumps({k: v for k, v in body.items() if v}, ensure_ascii=False), encoding="utf-8")
            partial.replace(target)
            return True
        except OSError:
            return False

    def pending(self) -> int:
        return len(list(self.requests.glob("*.json"))) if self.requests.exists() else 0

    def wait(self, timeout: float, stall: float = 120.0, poll: float = 10.0) -> None:
        """Waits for Velvet Display to answer the requests: until none are left, ``timeout`` passes, or nothing has been
        answered for ``stall`` seconds (Velvet Display isn't running, or isn't signed in)."""
        start = last_change = time.monotonic()
        left = self.pending()
        while left and time.monotonic() - start < timeout and time.monotonic() - last_change < stall:
            time.sleep(poll)
            now = self.pending()
            if now != left:
                left, last_change = now, time.monotonic()
