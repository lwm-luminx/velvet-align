"""The words to align, from where a venue may show them, never a scrape: the venue's own LRC, TTML or text file (its
Velvet Display Lyrics folder, "Artist - Title.lrc" or "<Spotify ID>.lrc"), or Musixmatch with the venue's own key
(``MUSIXMATCH_API_KEY``). Musixmatch's words are used for the alignment and dropped; they're never written down."""

from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_STAMP = re.compile(r"\[(\d+):(\d{1,2}(?:[.:]\d+)?)\]")
_TAG = re.compile(r"^\[([a-zA-Z]+):(.*)\]$")


@dataclass
class Lyrics:
    lines: list[str]
    # Each line's start from line timing, when the source had it: the aligner works line by line inside these and
    # checks its result against them.
    times: list[float | None]
    # Whether the words are the venue's own, so a TTML copy with the words may be kept.
    venue_owned: bool
    source: str


def parse_lrc(text: str) -> list[tuple[float, str]]:
    """``[mm:ss.xx] words`` lines (several stamps on a repeated line), ``[offset:±ms]`` applied, tags skipped."""
    lines: list[tuple[float, str]] = []
    offset = 0.0
    for raw in text.splitlines():
        rest = raw.strip()
        stamps: list[float] = []
        while rest.startswith("["):
            match = _STAMP.match(rest)
            if match:
                seconds = match.group(2).replace(":", ".")
                stamps.append(int(match.group(1)) * 60 + float(seconds))
                rest = rest[match.end():]
                continue
            tag = re.match(r"\[offset:\s*([+-]?\d+)\s*\]", rest, re.IGNORECASE)
            if tag:
                offset = -int(tag.group(1)) / 1000
            close = rest.find("]")
            if close < 0:
                break
            rest = rest[close + 1:]
        lines += [(stamp, rest.strip()) for stamp in stamps]
    return sorted(((max(0.0, t + offset), words) for t, words in lines), key=lambda line: line[0])


def parse_ttml_lines(text: str) -> list[tuple[float | None, str]]:
    """Each ``<p>``'s begin and text."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(text)
    out: list[tuple[float | None, str]] = []
    for element in root.iter():
        if element.tag.split("}")[-1] != "p":
            continue
        words = re.sub(r"\s+", " ", "".join(element.itertext())).strip()
        out.append((_ttml_seconds(element.get("begin")), words))
    return out


def _ttml_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    for suffix, scale in (("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)):
        if value.endswith(suffix):
            try:
                return float(value[: -len(suffix)]) * scale
            except ValueError:
                return None
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def from_file(path: Path) -> Lyrics:
    content = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".lrc":
        timed = parse_lrc(content)
        return Lyrics([w for _, w in timed], [t for t, _ in timed], True, "venue-lrc")
    if suffix in (".ttml", ".xml"):
        timed = parse_ttml_lines(content)
        return Lyrics([w for _, w in timed], [t for t, _ in timed], True, "venue-ttml")
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    return Lyrics(lines, [None] * len(lines), True, "venue-text")


def _normalized_name(name: str) -> str:
    folded = unicodedata.normalize("NFKD", name.casefold())
    return "".join(c for c in folded if c.isalnum())


def from_folder(folder: Path, title: str | None, artist: str | None, spotify_ids: list[str]) -> Lyrics | None:
    """The venue's file for the song, named as Velvet Display looks for it."""
    if not folder.is_dir():
        return None
    names = list(spotify_ids)
    if title and artist:
        names.append(f"{artist} - {title}")
    if title:
        names.append(title)
    files = [f for f in folder.iterdir() if f.suffix.lower() in (".lrc", ".ttml", ".txt")]
    for name in map(_normalized_name, names):
        # A timed file first: LRC, then TTML, then plain text.
        for suffix in (".lrc", ".ttml", ".txt"):
            for file in files:
                if file.suffix.lower() == suffix and _normalized_name(file.stem) == name:
                    return from_file(file)
    return None


def from_musixmatch(title: str, artist: str | None, duration: float | None, key: str | None = None) -> Lyrics | None:
    """Musixmatch's synced lyrics (``matcher.subtitle.get``), else its plain lyrics (``matcher.lyrics.get``), with the
    venue's key. Not venue-owned: never written anywhere."""
    key = key or os.environ.get("MUSIXMATCH_API_KEY")
    if not key or not title:
        return None
    query = {"q_track": title, "apikey": key, "subtitle_format": "lrc"}
    if artist:
        query["q_artist"] = artist
    if duration:
        query["f_subtitle_length"] = str(int(round(duration)))
        query["f_subtitle_length_max_deviation"] = "3"
    body = _get("https://api.musixmatch.com/ws/1.1/matcher.subtitle.get", query)
    subtitle = (((body or {}).get("message") or {}).get("body") or {})
    subtitle = subtitle.get("subtitle") if isinstance(subtitle, dict) else None
    if subtitle and subtitle.get("subtitle_body"):
        timed = parse_lrc(subtitle["subtitle_body"])
        if timed:
            return Lyrics([w for _, w in timed], [t for t, _ in timed], False, "musixmatch")
    query = {"q_track": title, "apikey": key}
    if artist:
        query["q_artist"] = artist
    body = _get("https://api.musixmatch.com/ws/1.1/matcher.lyrics.get", query)
    lyrics = (((body or {}).get("message") or {}).get("body") or {})
    lyrics = lyrics.get("lyrics") if isinstance(lyrics, dict) else None
    words = (lyrics or {}).get("lyrics_body")
    if not words:
        return None
    # The footer starts at its row of asterisks.
    lines = [line.strip() for line in words.split("*******")[0].splitlines() if line.strip()]
    return Lyrics(lines, [None] * len(lines), False, "musixmatch") if lines else None


def _get(url: str, query: dict) -> dict | None:
    try:
        with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(query), timeout=20) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except Exception:
        return None
