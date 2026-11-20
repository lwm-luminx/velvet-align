"""Who the recording is: identifiers from the file's tags (what MusicBrainz Picard and the stores write), the
Chromaprint fingerprint (``fpcalc``, run locally, free), and, when the venue runs one, a local MusicBrainz mirror (CC0
dumps plus the replication feed) for the recording's works and how it performs them. The AcoustID web service is free
only for non-commercial use, so it isn't called."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .timing import Recording, WorkLink


def read_tags(path: Path, recording: Recording) -> None:
    """Fills what the command line left out from the file's tags: title, artist, album, ISRC, MusicBrainz recording
    ID, barcode. Needs mutagen (``velvet-align[tags]``); without it, nothing."""
    try:
        import mutagen  # type: ignore
    except ImportError:
        return
    try:
        audio = mutagen.File(str(path))
    except Exception:
        return
    if audio is None or audio.tags is None:
        return
    tags = audio.tags

    def first(*keys: str) -> str | None:
        for key in keys:
            try:
                value = tags.get(key)
            except Exception:
                value = None
            if value is None:
                continue
            if hasattr(value, "text"):
                value = value.text
            if hasattr(value, "data"):
                value = value.data
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            if isinstance(value, bytes):
                value = value.decode("utf-8", "ignore")
            if value:
                return str(value).strip()
        return None

    recording.title = recording.title or first("TIT2", "\xa9nam", "title") or ""
    recording.artist = recording.artist or first("TPE1", "\xa9ART", "artist")
    recording.album = recording.album or first("TALB", "\xa9alb", "album")
    recording.isrc = recording.isrc or first("TSRC", "----:com.apple.iTunes:ISRC", "isrc")
    recording.musicbrainz_recording_id = recording.musicbrainz_recording_id or first(
        "UFID:http://musicbrainz.org", "----:com.apple.iTunes:MusicBrainz Track Id", "musicbrainz_trackid")
    recording.barcode = recording.barcode or first("TXXX:BARCODE", "----:com.apple.iTunes:BARCODE", "barcode")
    if recording.duration is None and getattr(audio, "info", None) is not None:
        recording.duration = round(float(audio.info.length), 3)


def fingerprint(path: Path) -> tuple[str | None, float | None]:
    """Chromaprint's compressed fingerprint of the first two minutes and the duration, from ``fpcalc``; (None, None)
    without it (``brew install chromaprint``)."""
    if not shutil.which("fpcalc"):
        return None, None
    try:
        out = subprocess.run(["fpcalc", "-json", str(path)], capture_output=True, text=True, timeout=120, check=True)
        data = json.loads(out.stdout)
        return data.get("fingerprint"), data.get("duration")
    except Exception:
        return None, None


def fingerprint_timeline(path: Path) -> list[int] | None:
    """Chromaprint's raw sub-fingerprints for the whole file (about eight a second), for a film's timeline; not
    the default two-minute mode."""
    if not shutil.which("fpcalc"):
        return None
    try:
        out = subprocess.run(["fpcalc", "-raw", "-length", "0", "-json", str(path)], capture_output=True, text=True,
                             timeout=1800, check=True)
        return [int(v) & 0xFFFFFFFF for v in json.loads(out.stdout).get("fingerprint", [])]
    except Exception:
        return None


def similarity(a: list[int], b: list[int], max_shift: int = 16) -> float:
    """How alike two raw fingerprints are, 0 to 1 (1 is identical bits), at their best alignment within
    ``max_shift`` sub-fingerprints: the same recording from another source scores well over 0.65."""
    best = 0.0
    for shift in range(-max_shift, max_shift + 1):
        pairs = list(zip(a[max(0, shift):], b[max(0, -shift):]))
        if len(pairs) < 8:
            continue
        differing = sum(bin((x ^ y) & 0xFFFFFFFF).count("1") for x, y in pairs)
        best = max(best, 1 - differing / (32 * len(pairs)))
    return best


# MARK: Local MusicBrainz mirror

_RECORDING_BY_ISRC = """
    SELECT r.gid FROM musicbrainz.isrc i JOIN musicbrainz.recording r ON r.id = i.recording WHERE i.isrc = %s
    ORDER BY r.id LIMIT 1
"""

_WORKS = """
    SELECT w.gid, w.name, iswc.iswc, lat.name
    FROM musicbrainz.recording r
    JOIN musicbrainz.l_recording_work lrw ON lrw.entity0 = r.id
    JOIN musicbrainz.work w ON w.id = lrw.entity1
    LEFT JOIN musicbrainz.iswc iswc ON iswc.work = w.id
    LEFT JOIN musicbrainz.link_attribute la ON la.link = lrw.link
    LEFT JOIN musicbrainz.link_attribute_type lat ON lat.id = la.attribute_type
    WHERE r.gid = %s
    ORDER BY lrw.link_order, w.id
"""


def works_from_rows(rows: list[tuple]) -> list[WorkLink]:
    """MusicBrainz's "recording of" rows (work MBID, name, ISWC, link attribute) as work links: its medley and cover
    attributes become those kinds, live a variant. MusicBrainz has no time ranges, so medley ranges come from the
    command line or later from audio."""
    works: dict[str, dict] = {}
    for gid, name, iswc, attribute in rows:
        work = works.setdefault(str(gid), {"name": name, "iswc": iswc, "attributes": set()})
        if iswc and not work["iswc"]:
            work["iswc"] = iswc
        if attribute:
            work["attributes"].add(attribute.lower())
    out: list[WorkLink] = []
    for gid, work in works.items():
        attributes = work["attributes"]
        kind = ("medley" if "medley" in attributes else "cover" if "cover" in attributes
                else "variant" if "live" in attributes else "original")
        out.append(WorkLink(title=work["name"], kind=kind, iswc=work["iswc"], musicbrainz_work_id=gid))
    return out


def musicbrainz_lookup(dsn: str, recording: Recording) -> list[WorkLink]:
    """The recording's MBID (by ISRC) and works from a local MusicBrainz mirror; needs ``velvet-align[musicbrainz]``."""
    import psycopg  # type: ignore

    with psycopg.connect(dsn) as connection, connection.cursor() as cursor:
        if not recording.musicbrainz_recording_id and recording.isrc:
            cursor.execute(_RECORDING_BY_ISRC, ("".join(c for c in recording.isrc if c.isalnum()).upper(),))
            row = cursor.fetchone()
            if row:
                recording.musicbrainz_recording_id = str(row[0])
        if not recording.musicbrainz_recording_id:
            return []
        cursor.execute(_WORKS, (recording.musicbrainz_recording_id,))
        return works_from_rows(cursor.fetchall())
