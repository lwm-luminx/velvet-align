"""Downloads the public domain songs in songs.json into .cache/ for velvet-align's tests, and checks each download
against its pinned sha256. Nothing it downloads is committed.

    python tests/public_domain/fetch.py           # fetch what's missing; fail on a changed source
    python tests/public_domain/fetch.py --pin     # fetch and write the sha256s into songs.json (review the diff)

Only the standard library, so CI can run it before installing anything."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "songs.json"
CACHE = HERE / ".cache"
USER_AGENT = "velvet-align-tests/1.0 (https://github.com/lwm-luminx/velvet-align)"
# Lines that label a part of the song rather than being sung.
_LABEL = re.compile(r"^(chorus|refrain|verse|stanza)\b[\s.:\dIVX]*$", re.IGNORECASE)


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def lyrics_path(song: dict) -> Path:
    return CACHE / f"{song['id']}.txt"


def audio_path(song: dict) -> Path:
    suffix = Path(song["recording"]["download"]).suffix or ".audio"
    return CACHE / f"{song['id']}{suffix}"


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _check(name: str, data: bytes, entry: dict, pin: bool) -> None:
    digest = hashlib.sha256(data).hexdigest()
    if pin:
        entry["sha256"] = digest
    elif entry.get("sha256") and entry["sha256"] != digest:
        raise SystemExit(f"{name}: the source changed (sha256 {digest}, pinned {entry['sha256']}). Check it is "
                         "still the public domain text or recording, then run with --pin.")
    elif not entry.get("sha256"):
        print(f"{name}: not pinned yet (sha256 {digest}); run with --pin", file=sys.stderr)


def sung_lines(wikitext: str) -> list[str]:
    """The sung lines of a Wikisource page: its <poem> blocks without wiki markup, part labels or blank lines."""
    lines: list[str] = []
    for block in re.findall(r"<poem[^>]*>(.*?)</poem>", wikitext, re.S | re.I):
        block = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", block, flags=re.S | re.I)
        block = re.sub(r"\{\{[^{}]*\}\}", "", block)
        block = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", block)
        block = re.sub(r"'''?|<[^>]+>", "", block)
        for raw in block.splitlines():
            line = re.sub(r"\s+", " ", raw.replace("&nbsp;", " ")).strip(" :")
            if line and not _LABEL.match(line):
                lines.append(line)
    return lines


def fetch(pin: bool = False, only: set[str] | None = None) -> dict:
    data = manifest()
    CACHE.mkdir(exist_ok=True)
    for song in data["songs"]:
        if only and song["id"] not in only:
            continue
        if pin or not lyrics_path(song).exists():
            raw = _download(song["lyrics"]["raw"])
            _check(f"{song['id']} lyrics", raw, song["lyrics"], pin)
            lines = sung_lines(raw.decode("utf-8"))
            if not lines:
                raise SystemExit(f"{song['id']}: no <poem> lines at {song['lyrics']['source']}")
            lyrics_path(song).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if song.get("recording") and (pin or not audio_path(song).exists()):
            audio = _download(song["recording"]["download"])
            _check(f"{song['id']} recording", audio, song["recording"], pin)
            audio_path(song).write_bytes(audio)
    if pin:
        MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pin", action="store_true", help="write each download's sha256 into songs.json")
    parser.add_argument("songs", nargs="*", help="only these song ids")
    args = parser.parse_args()
    fetch(args.pin, set(args.songs) or None)
    print(f"Fetched into {CACHE}")
