"""Measure the release CLI against private references or 24 generated macOS speech clips."""
import argparse
import array
import functools
import json
import math
import statistics
import subprocess
import tempfile
import wave
from pathlib import Path

RATE = 16000


def synthetic(folder):
    @functools.lru_cache(None)
    def word(voice, text):
        path = folder / f"{voice}-{text}.wav"
        subprocess.run(["say", "-v", voice, "-r", "190", "-o", path,
                        "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
        with wave.open(str(path)) as src:
            samples = array.array("h", src.readframes(src.getnframes()))
        # Trim leading and trailing silence before placing the word on the beat.
        threshold = max(map(abs, samples)) * 0.025
        voiced = [i for i, x in enumerate(samples) if abs(x) > threshold]
        return samples[voiced[0]:voiced[-1] + 1]

    for voice in ("Samantha", "Daniel", "Karen"):
        for mode in range(8):
            lines = ["sun and rain", "red and gold", "sun and rain"]
            audio = array.array("h", [0]) * (RATE // 2)
            starts = []
            for i, line in enumerate(lines):
                starts.append([])
                for j, token in enumerate(line.split()):
                    starts[-1].append(len(audio) / RATE)
                    samples = word(voice, token)
                    # Vary pitch and tempo together, with an optional instrumental break.
                    step = (0.85, 1.0, 1.15, 1.3)[mode % 4] * (1, 0.94, 1.06)[j]
                    audio.extend(samples[int(k * step)] for k in range(int(len(samples) / step)))
                    audio.extend([0] * (RATE // 12))
                audio.extend([0] * (RATE * 2 if mode >= 4 and i == 0 else RATE // 3))
            if mode >= 4:
                for k, sample in enumerate(audio):
                    tone = 900 * math.sin(2 * math.pi * 220 * k / RATE)
                    audio[k] = max(-32768, min(32767, sample + int(tone)))
            path = folder / f"{voice}-{mode}.wav"
            with wave.open(str(path), "wb") as dst:
                dst.setparams((1, 2, RATE, 0, "NONE", ""))
                dst.writeframes(audio.tobytes())
            lyrics = path.with_suffix(".txt")
            lyrics.write_text("\n".join(lines))
            yield path, lyrics, starts


def corpus(path):
    for case in json.loads(path.read_text()):
        yield path.parent / case["audio"], path.parent / case["lyrics"], case["starts"]


def measure(cases, binary, mix, folder):
    syllables, lines = [], []
    flagged = 0
    for i, (audio, lyrics, starts) in enumerate(cases):
        out = folder / str(i)
        cmd = [binary, "--audio", audio, "--lyrics", lyrics, "--out", out,
               "--no-audiencekit", "--no-musicbrainz"]
        if mix:
            cmd.append("--no-separate")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        document, = out.glob("*.json")
        sung = [line for line in json.loads(document.read_text())["lines"] if line["syllables"]]
        if not sung or len(sung) != len(starts):
            raise ValueError(f"{audio.name}: expected {len(starts)} sung lines, got {len(sung)}")
        for n, (line, reference) in enumerate(zip(sung, starts), 1):
            if len(line["syllables"]) != len(reference):
                raise ValueError(f"{audio.name}: syllable count differs on line {n}")
            if not all(math.isfinite(t) and t >= 0 for t in reference):
                raise ValueError(f"{audio.name}: invalid reference on line {n}")
            lines.append(abs(line["start"] - reference[0]))
            flagged += int("flag" in line)
            syllables.extend(abs(s["start"] - t) for s, t in zip(line["syllables"], reference))
    if not lines:
        raise ValueError("No recordings scored")
    return dict(recordings=i + 1, lines=len(lines), syllables=len(syllables), flagged=flagged,
                median_ms=round(statistics.median(syllables) * 1000, 2),
                p95_ms=round(sorted(syllables)[math.ceil(.95 * len(syllables)) - 1] * 1000, 2),
                lines_within_250ms=sum(x <= .25 for x in lines) / len(lines),
                syllables_over_1s=sum(x > 1 for x in syllables) / len(syllables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--binary", default="target/release/velvet-align")
    parser.add_argument("--no-separate", action="store_true")
    parser.add_argument("--check", action="store_true", help="fail if proposed accuracy targets are missed")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cases = corpus(args.manifest) if args.manifest else synthetic(root)
        result = measure(cases, args.binary, args.no_separate, root)
        print(json.dumps(result, indent=2))
        if args.check and not (result["median_ms"] <= 80 and result["p95_ms"] <= 250
                               and result["lines_within_250ms"] >= .95 and result["syllables_over_1s"] < .01):
            raise SystemExit("Accuracy targets missed")
