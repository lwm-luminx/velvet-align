# velvet-align 0.8.0

- Partial LRC, TTML and caller-supplied timestamps now guide alignment. Untimed lines share the preceding anchor's window, with a separate window for an untimed intro.
- Revisions to line timing invalidate cached alignments, including local files and AudienceKit answers during library sweeps. The filename convention and C interface are unchanged.
- Flagged passages trigger local inference on the original mix. The aligner merges overlapping windows, keeps 1.5 seconds of context on each side and reuses vocal evidence elsewhere. Only clean, nonoverlapping corrections replace flagged lines. Manual Bad Timing requests and explicit mix-only runs keep their chosen source.
- Each timing file reports a confidence-weighted review score, marks scores below 80 as poor and locates flagged lines in ten-second windows. Run `velvet-align --quality /path/to/Timing` to review existing files, lowest score first.
- Compact Velvet JSON retains the version 1 schema. Simultaneous highlights share one point and unusually long lines use at most 120 points. The final silent tail of each pitch contour is implicit.
- The weekly models workflow checks onset accuracy against 24 generated speech clips. The same scoring script accepts private, annotated recordings. See the contributing guide for the reference format.

- Timing JSON, TTML, the feature cache, library index and agent status use unique same-directory temporary files and atomic replacement. The companion files are individually atomic.

## Singing benchmark and calibration

Run `cargo run --release --example singing -- /path/to/pairs.json`. The manifest is a JSON array of pairs such as `[["/local/take.m4a","/local/reference.lrc"]]`. Keep both the references and the manifest private. The benchmark aligns the entire mix after removing all reference timestamps and prints only numeric recording indexes, timestamp errors, confidence and flags. It measures line starts. This is a separate test from the generated syllable benchmark.

The local run used 24 distinct recording and reference pairs in a fixed shuffled order. The first ten recordings (458 sung lines) set the two bands. Of 34 unflagged lines with confidence below 0.40, 26 fell within 500 ms of the reference. Of 147 above or at 0.40, 126 did. Rounded agreement gives 76 and 86 points respectively. A flagged line gets zero review credit to prioritize inspection even if its start happens to agree. The score is a heuristic. In particular, low acoustic confidence does not prove a bad onset.

| Sample | Lines | Median absolute error | 95th percentile | Within 250 ms | Within 500 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration, 10 recordings | 458 | 120 ms | 9.02 s | 308 | 351 |
| Held out, 14 recordings | 603 | 170 ms | 4.25 s | 384 | 468 |
| Combined | 1,061 | 160 ms | 6.56 s | 692 | 819 |

On held-out recordings, 27 of 32 marginal and 169 of 184 stronger unflagged lines were within 500 ms. Of 387 flagged lines, 272 also landed within 500 ms. The references are cached LRC timestamps and can themselves be wrong. The benchmark does not measure vocal separation, regional retries or syllable timing accuracy.

A separate exploratory live recording had 22 lines, a 390 ms median error and 11 starts within 500 ms. Its reference could not be matched by recording ID, so it was excluded from calibration and validation. More verified live references are needed.
