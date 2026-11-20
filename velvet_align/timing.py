"""From character times to Velvet JSON (``velvet-syllables/1``), the timing file Velvet Display reads
(StaffKit's ``SyllableTiming``): the recording's identity, its works, the lyric and model versions, and each line's
digest, times and syllables (lengths in the line's NFC scalars), never the words."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

from . import text

FORMAT = "velvet-syllables/1"
# Below this mean character probability a syllable is a guess; a line mostly of guesses is flagged as a mismatch
# (the audio sings something other than these words there: a cover's changed line, a skipped verse).
LOW_CONFIDENCE = 0.35
# A line whose aligned start is this far from the line timing it was checked against is flagged as drift.
DRIFT_SECONDS = 1.5


@dataclass
class Recording:
    title: str
    artist: str | None = None
    album: str | None = None
    isrc: str | None = None
    musicbrainz_recording_id: str | None = None
    fingerprint: str | None = None
    duration: float | None = None
    spotify_track_ids: list[str] = field(default_factory=list)
    barcode: str | None = None
    artwork_url: str | None = None

    @property
    def key(self) -> str:
        """The same identity as StaffKit's ``MediaRecording.key``: MBID, else ISRC, else fingerprint, else title,
        artist and album. Never a file hash."""
        if self.musicbrainz_recording_id and self.musicbrainz_recording_id.strip():
            return "mbid:" + self.musicbrainz_recording_id.strip().lower()
        if self.isrc:
            isrc = "".join(c for c in self.isrc if c.isalnum()).upper()
            if isrc:
                return "isrc:" + isrc
        if self.fingerprint:
            return "fp:" + text.sha(self.fingerprint, 24)
        fallback = "|".join(text.normalized(part or "") for part in (self.title, self.artist, self.album))
        return "meta:" + text.sha(fallback, 24)

    def to_json(self) -> dict:
        out: dict = {"title": self.title}
        for key, value in (("artist", self.artist), ("album", self.album), ("isrc", self.isrc),
                           ("musicbrainzRecordingId", self.musicbrainz_recording_id),
                           ("fingerprint", self.fingerprint), ("duration", self.duration)):
            if value is not None:
                out[key] = value
        if self.spotify_track_ids:
            out["spotifyTrackIds"] = self.spotify_track_ids
        if self.barcode or self.artwork_url:
            release = {}
            if self.barcode:
                release["barcode"] = self.barcode
            if self.artwork_url:
                release["artworkUrl"] = self.artwork_url
            out["release"] = release
        return out


@dataclass
class WorkLink:
    """How the recording performs a work (StaffKit's ``RecordingWorkLink``)."""
    title: str
    kind: str = "original"  # original | cover | variant | medley | mashup
    start: float | None = None
    end: float | None = None
    iswc: str | None = None
    musicbrainz_work_id: str | None = None
    lyrics: str | None = None

    KINDS = ("original", "cover", "variant", "medley", "mashup")

    @classmethod
    def parse(cls, spec: str) -> "WorkLink":
        """``title=Bring Him Home,kind=medley,start=0,end=105,iswc=T-...,mbid=...``"""
        values: dict[str, str] = {}
        for part in spec.split(","):
            if "=" in part:
                key, value = part.split("=", 1)
                values[key.strip().lower()] = value.strip()
        kind = values.get("kind", "original")
        if kind not in cls.KINDS:
            raise ValueError(f"kind must be one of {', '.join(cls.KINDS)}")
        return cls(title=values.get("title", ""), kind=kind,
                   start=float(values["start"]) if values.get("start") else None,
                   end=float(values["end"]) if values.get("end") else None,
                   iswc=values.get("iswc"), musicbrainz_work_id=values.get("mbid"))

    def to_json(self) -> dict:
        work: dict = {"title": self.title}
        if self.iswc:
            work["iswc"] = self.iswc
        if self.musicbrainz_work_id:
            work["musicbrainzWorkId"] = self.musicbrainz_work_id
        if self.lyrics:
            work["lyrics"] = self.lyrics
        out: dict = {"work": work, "kind": self.kind}
        if self.start is not None:
            out["start"] = self.start
        if self.end is not None:
            out["end"] = self.end
        return out


@dataclass
class CharTime:
    """One aligned character of a line: its index in the line's NFC scalars, when it's sung, how sure."""
    index: int
    start: float
    end: float
    score: float


def syllable_line(line: str, chars: list[CharTime], line_time: float | None, next_time: float | None,
                  syllables=None) -> dict:
    """A timing file line from its aligned characters: each syllable starts at its first aligned character and ends
    where the next starts (the last at its last character's end, so a held vowel keeps its length)."""
    body = text.scalars(line)
    if not body or not any(c.isalnum() for c in body):
        start = line_time or 0.0
        return {"digest": "", "start": start, "end": next_time if next_time is not None else start, "syllables": []}
    pieces = (syllables or text.syllables)(body)
    by_index = {c.index: c for c in chars}
    spans: list[tuple[int, int]] = []
    at = 0
    for piece in pieces:
        spans.append((at, at + len(piece)))
        at += len(piece)
    timed: list[dict] = []
    for start, end in spans:
        hits = [by_index[i] for i in range(start, end) if i in by_index]
        timed.append({
            "length": end - start,
            "start": hits[0].start if hits else None,
            "end": hits[-1].end if hits else None,
            "confidence": round(sum(h.score for h in hits) / len(hits), 3) if hits else 0.0,
        })
    _fill_gaps(timed, line_time, next_time)
    for current, following in zip(timed, timed[1:]):
        current["end"] = max(current["start"], following["start"])
    for syllable in timed:
        syllable["start"] = round(syllable["start"], 3)
        syllable["end"] = round(max(syllable["start"], syllable["end"]), 3)
    out = {"digest": text.digest(body), "start": timed[0]["start"], "end": timed[-1]["end"], "syllables": timed}
    mean = sum(s["confidence"] for s in timed) / len(timed)
    if mean < LOW_CONFIDENCE:
        out["flag"] = "mismatch"
    elif line_time is not None and abs(out["start"] - line_time) > DRIFT_SECONDS:
        out["flag"] = "drift"
    return out


def _fill_gaps(timed: list[dict], line_time: float | None, next_time: float | None) -> None:
    """Syllables with no aligned character (digits, symbols the model can't spell) get times between their
    neighbours, by length."""
    known = [i for i, s in enumerate(timed) if s["start"] is not None]
    if not known:
        start = line_time or 0.0
        end = next_time if next_time is not None else start + 0.4 * len(timed)
        step = (end - start) / max(1, len(timed))
        for i, syllable in enumerate(timed):
            syllable["start"], syllable["end"] = start + i * step, start + (i + 1) * step
        return
    for i, syllable in enumerate(timed):
        if syllable["start"] is not None:
            continue
        before = max((k for k in known if k < i), default=None)
        after = min((k for k in known if k > i), default=None)
        lo = timed[before]["end"] if before is not None else (line_time if line_time is not None else timed[after]["start"] - 0.3)
        hi = timed[after]["start"] if after is not None else lo + 0.3
        syllable["start"], syllable["end"] = lo, max(lo, hi)


def document(recording: Recording, works: list[WorkLink], lyric_lines: list[str], lines: list[dict],
             model: str) -> dict:
    return {
        "format": FORMAT,
        "recording": recording.to_json(),
        "works": [w.to_json() for w in works],
        "lyricVersion": text.lyric_version(lyric_lines),
        "model": model,
        "createdAt": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "lines": lines,
    }


def cache_key(recording: Recording, lyric_lines: list[str], model: str) -> str:
    return f"{recording.key}|{text.lyric_version(lyric_lines)}|{model}"


def file_name(recording: Recording, lyric_lines: list[str], model: str) -> str:
    """The file the timing is cached as, as StaffKit's ``SyllableTiming.fileName``."""
    return text.sha(cache_key(recording, lyric_lines, model), 24) + ".json"


def ttml(lyric_lines: list[str], lines: list[dict], title: str | None = None, artist: str | None = None) -> str:
    """The timing with its words as TTML (StaffKit's ``SyllableTTML.document``), only for words the venue may keep."""
    from xml.sax.saxutils import escape

    def clock(seconds: float) -> str:
        ms = int(round(max(0.0, seconds) * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"

    by_digest: dict[str, list[str]] = {}
    for line in lyric_lines:
        body = text.scalars(line)
        if body:
            by_digest.setdefault(text.digest(body), []).append(body)
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" '
           'xmlns:itunes="http://music.apple.com/lyric-ttml-internal" itunes:timing="Word" xml:lang="en">',
           "<head><metadata>"
           + (f"<ttm:title>{escape(title)}</ttm:title>" if title else "")
           + (f'<ttm:agent type="person"><ttm:name>{escape(artist)}</ttm:name></ttm:agent>' if artist else "")
           + "</metadata></head>"]
    end = lines[-1]["end"] if lines else 0
    out.append(f'<body dur="{clock(end)}">')
    out.append(f'<div begin="{clock(lines[0]["start"] if lines else 0)}" end="{clock(end)}">')
    for line in lines:
        if not line["syllables"] or not by_digest.get(line["digest"]):
            continue
        body = by_digest[line["digest"]].pop(0)
        if sum(s["length"] for s in line["syllables"]) != len(body):
            continue
        spans = []
        at = 0
        for s in line["syllables"]:
            piece = body[at:at + s["length"]]
            at += s["length"]
            word = piece.rstrip()
            spans.append(f'<span begin="{clock(s["start"])}" end="{clock(s["end"])}">{escape(word)}</span>'
                         + (" " if word != piece else ""))
        out.append(f'<p begin="{clock(line["start"])}" end="{clock(line["end"])}">{"".join(spans)}</p>')
    out += ["</div>", "</body>", "</tt>", ""]
    return "\n".join(out)
