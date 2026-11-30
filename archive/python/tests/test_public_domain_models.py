"""velvet-align end to end, with the models, on public domain recordings (tests/public_domain): Demucs separates the
vocals, wav2vec2 and the CTC aligner time the words. Slow, and the first run downloads about 1.5 GB of models, so it
runs only with ``VELVET_ALIGN_MODELS=1`` and ``velvet-align[align]`` installed:

    python tests/public_domain/fetch.py && VELVET_ALIGN_MODELS=1 pytest -q tests/test_public_domain_models.py -s
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent / "public_domain"
_spec = importlib.util.spec_from_file_location("public_domain_fetch", HERE / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

pytestmark = pytest.mark.skipif(os.environ.get("VELVET_ALIGN_MODELS") != "1",
                                reason="the models run only with VELVET_ALIGN_MODELS=1")

RECORDED = [s for s in fetch.manifest()["songs"] if s.get("recording")]
# Old cylinders are noisy and the singers sometimes change the words, so these are floors, not targets.
MIN_TIMED_SHARE = 0.8
REFERENCE_TOLERANCE = 0.5


@pytest.mark.parametrize("separate", [True, False], ids=["vocal-stem", "whole-mix"])
@pytest.mark.parametrize("song", RECORDED, ids=lambda s: s["id"])
def test_a_public_domain_recording_is_timed(song, separate, tmp_path: Path, capsys):
    pytest.importorskip("torch")
    from velvet_align import cli

    if not fetch.audio_path(song).exists() or not fetch.lyrics_path(song).exists():
        fetch.fetch(only={song["id"]})
    out = tmp_path / "Timing"
    argv = ["--audio", str(fetch.audio_path(song)), "--title", song["title"], "--artist",
            song["recording"]["performer"], "--lyrics", str(fetch.lyrics_path(song)), "--out", str(out),
            "--no-musicbrainz", "--no-audiencekit"]
    if not separate:
        argv.append("--no-separate")
    assert cli.main(argv) == 0
    [timing_file] = list(out.glob("*.json"))
    document = json.loads(timing_file.read_text(encoding="utf-8"))
    sung = [line for line in document["lines"] if line["syllables"]]
    starts = [line["start"] for line in sung]
    print(f"\n{song['id']} ({'vocal stem' if separate else 'whole mix'}): line starts {starts}")
    print("flags:", [(i, line["flag"]) for i, line in enumerate(document["lines"]) if line.get("flag")])

    assert starts == sorted(starts)
    clean = [line for line in sung if not line.get("flag")]
    assert len(clean) >= MIN_TIMED_SHARE * len(sung)
    for line in sung:
        for a, b in zip(line["syllables"], line["syllables"][1:]):
            assert a["start"] <= b["start"]
    # Not to keep the words: the venue's own text file is the source, so the TTML copy may.
    assert timing_file.with_suffix(".ttml").exists()

    reference = song.get("reference")
    if reference:
        # Line starts measured by ear on this recording, one per sung line.
        assert starts == pytest.approx(reference["line_starts"], abs=REFERENCE_TOLERANCE)
