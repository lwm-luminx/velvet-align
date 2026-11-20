"""The recording's MusicBrainz identity from MusicBrainz's web service, the same order as StaffKit's
``SongIdentifier``: the file's MusicBrainz tag, else its ISRC (the recording closest in length), else a search by
artist and title (score 90 or more, length within 10 seconds). The recording's MBID goes into the timing file, so
Velvet Display shares a venue's own copy of a song by it (``reportRecordingTiming``) and any venue whose copy is the
same recording finds the timing.

MusicBrainz asks for at most one request a second and a User-Agent that names the client; this one names the tool and
audiencekit.com, never a person. A local mirror (``--musicbrainz-server``) has no limit. The AcoustID web service is
free only for non-commercial use, so it isn't called."""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__
from .timing import Recording, WorkLink

SERVER = "https://musicbrainz.org/ws/2"
USER_AGENT = f"velvet-align/{__version__} ( https://audiencekit.com )"
INTERVAL = 1.1
BACKOFF = (2, 4, 8, 16)
MIN_SCORE = 90
LENGTH_SLACK = 10.0
MBID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_LUCENE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


class Client:
    """MusicBrainz's web service, one request at a time and at most one a second (none for a local mirror)."""

    def __init__(self, server: str | None = None):
        self.server = (server or SERVER).rstrip("/")
        self.interval = INTERVAL if self.server == SERVER else 0.0
        self.last = 0.0

    def get(self, path: str, query: dict) -> dict | None:
        """The JSON reply, or None for not found. MusicBrainz answers 503 when it's busy or we're too fast: each one is
        tried again after 2, 4, 8 and 16 seconds, as are timeouts and dropped connections, before giving up."""
        query = dict(query, fmt="json")
        url = f"{self.server}/{path}?{urllib.parse.urlencode(query)}"
        for attempt in range(len(BACKOFF) + 1):
            self._wait()
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=20) as reply:
                    return json.loads(reply.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if error.code not in (429, 500, 502, 503, 504) or attempt == len(BACKOFF):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == len(BACKOFF):
                    raise
            time.sleep(BACKOFF[attempt])
        return None

    def _wait(self) -> None:
        pause = self.last + self.interval - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self.last = time.monotonic()

    def recording(self, mbid: str) -> dict | None:
        return self.get(f"recording/{mbid}", {"inc": "artist-credits+isrcs+work-rels+url-rels"})

    def by_isrc(self, isrc: str) -> list[dict]:
        found = self.get(f"isrc/{isrc}", {"inc": "artist-credits"})
        return (found or {}).get("recordings") or []

    def search(self, title: str, artist: str, limit: int = 5) -> list[dict]:
        query = f'recording:"{_quoted(title)}" AND artist:"{_quoted(artist)}"'
        found = self.get("recording", {"query": query, "limit": str(limit)})
        return (found or {}).get("recordings") or []


def _quoted(value: str) -> str:
    """A phrase for MusicBrainz's Lucene search, its special characters escaped."""
    return _LUCENE.sub(r"\\\1", value)


def mbid(value: str | None) -> str | None:
    """The MBID in a bare id or a musicbrainz.org link."""
    found = MBID.search((value or "").lower())
    return found.group(0) if found else None


def artist(entry: dict) -> str | None:
    credits = entry.get("artist-credit") or []
    name = "".join((credit.get("name") or "") + (credit.get("joinphrase") or "") for credit in credits).strip()
    return name or None


def works(entry: dict) -> list[WorkLink]:
    """The recording's "performance" relations as work links: medley and cover attributes become those kinds, live
    a variant (as ``identity.works_from_rows`` does for a local mirror)."""
    out = []
    for relation in entry.get("relations") or []:
        work = relation.get("work")
        if relation.get("target-type") != "work" or not work:
            continue
        attributes = {attribute.lower() for attribute in relation.get("attributes") or []}
        kind = ("medley" if "medley" in attributes else "cover" if "cover" in attributes
                else "variant" if "live" in attributes else "original")
        iswcs = work.get("iswcs") or []
        out.append(WorkLink(title=work.get("title") or "", kind=kind, iswc=iswcs[0] if iswcs else None,
                            musicbrainz_work_id=work.get("id")))
    return out


SPOTIFY_TRACK = re.compile(r"open\.spotify\.com/track/([A-Za-z0-9]{22})")


def spotify_track_ids(entry: dict) -> list[str]:
    """Spotify tracks MusicBrainz links to the recording (its "free streaming" URLs)."""
    found = []
    for relation in entry.get("relations") or []:
        match = SPOTIFY_TRACK.search(((relation.get("url") or {}).get("resource")) or "")
        if relation.get("target-type") == "url" and match and match.group(1) not in found:
            found.append(match.group(1))
    return found


def _closest(entries: list[dict], duration: float | None) -> dict | None:
    """The entry closest in length to the file (any, when the length isn't known), within ``LENGTH_SLACK``."""
    if not entries:
        return None
    if not duration:
        return entries[0]

    def off(entry: dict) -> float:
        length = entry.get("length")
        return abs(length / 1000 - duration) if length else LENGTH_SLACK

    best = min(entries, key=off)
    return best if off(best) <= LENGTH_SLACK else None


def identify(recording: Recording, client: Client) -> tuple[str, list[WorkLink]] | None:
    """Fills the recording's MBID (and its ISRC and artist when the file had none) from MusicBrainz; returns how it
    was found ("musicbrainz-tag", "isrc", "search") and the recording's works, or None when MusicBrainz has no
    recording that fits."""
    method = None
    found = None
    known = mbid(recording.musicbrainz_recording_id)
    if known:
        method, found = "musicbrainz-tag", client.recording(known)
    if found is None and recording.isrc:
        isrc = "".join(c for c in recording.isrc if c.isalnum()).upper()
        pick = _closest(client.by_isrc(isrc), recording.duration)
        if pick:
            method, found = "isrc", client.recording(pick["id"]) or pick
    if found is None and recording.title and recording.artist:
        hits = [hit for hit in client.search(recording.title, recording.artist) if (hit.get("score") or 0) >= MIN_SCORE]
        pick = _closest(hits, recording.duration)
        if pick:
            method, found = "search", client.recording(pick["id"]) or pick
    if found is None or not found.get("id"):
        return None
    recording.musicbrainz_recording_id = found["id"]
    recording.artist = recording.artist or artist(found)
    isrcs = found.get("isrcs") or []
    if not recording.isrc and len(isrcs) == 1:
        recording.isrc = isrcs[0]
    for track in spotify_track_ids(found):
        if track not in recording.spotify_track_ids:
            recording.spotify_track_ids.append(track)
    return method, works(found)


def identify_quietly(recording: Recording, client: Client) -> tuple[str, list[WorkLink]] | None:
    """``identify``, saying on stderr why MusicBrainz couldn't be asked instead of stopping the song."""
    try:
        return identify(recording, client)
    except Exception as error:  # MusicBrainz is optional; the song still times
        print(f"MusicBrainz: {error}", file=sys.stderr)
        return None
