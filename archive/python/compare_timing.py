"""Compares two Velvet timing files line by line (the Python tool's against the Rust tool's on the same song), for
the parity check after exporting the models: how far apart each line's start and each syllable's start are.

    python archive/python/compare_timing.py python.json rust.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(a: Path, b: Path) -> int:
    left, right = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    if left["lyricVersion"] != right["lyricVersion"]:
        print("Different words: the two files time different lyrics.")
        return 2
    starts, syllables = [], []
    for x, y in zip(left["lines"], right["lines"]):
        assert x["digest"] == y["digest"]
        if x["syllables"] and y["syllables"]:
            starts.append(abs(x["start"] - y["start"]))
            syllables += [abs(s["start"] - t["start"]) for s, t in zip(x["syllables"], y["syllables"])]
    if not starts:
        print("No sung lines to compare.")
        return 2
    starts.sort()
    syllables.sort()
    print(f"{len(starts)} lines: line starts differ by median {starts[len(starts) // 2]:.3f}s, worst {starts[-1]:.3f}s; "
          f"syllables median {syllables[len(syllables) // 2]:.3f}s, worst {syllables[-1]:.3f}s")
    flags = sum(1 for line in left["lines"] if line.get("flag")), sum(1 for line in right["lines"] if line.get("flag"))
    print(f"flagged lines: {flags[0]} and {flags[1]}")
    return 0 if starts[len(starts) // 2] < 0.1 else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
