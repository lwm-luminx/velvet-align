# Acknowledgements

velvet-align is open source (MIT, see [LICENSE](LICENSE)) and stands on other people's open work. This page credits
all of it. Anyone may use velvet-align in their own project: keep [LICENSE](LICENSE) with it (it carries the notices
of the code velvet-align ports, below), and keep the notices in [licenses/](licenses/) with any model you
redistribute.

## Code velvet-align ports

These parts of velvet-align are translations of other projects' source code. Their copyright notices and license
texts are in [LICENSE](LICENSE), after velvet-align's own.

| Project | What velvet-align takes from it | Where | License |
| --- | --- | --- | --- |
| [Chromaprint](https://github.com/acoustid/chromaprint), Copyright (C) 2010-2016 Lukas Lalinsky | The audio fingerprint (`TEST2`, what `fpcalc` and AcoustID use): chroma, chroma filter and normalizer, integral image, filters and classifiers, compressor. Only Chromaprint's MIT-licensed parts; its LGPL resampler (from FFmpeg) is not ported. | `src/chromaprint.rs` | MIT |
| [torchaudio](https://github.com/pytorch/audio), Copyright (c) 2017 Facebook Inc. (Soumith Chintala) | The sinc resampler (`functional.resample`, `_get_sinc_resample_kernel`), so the models hear what they heard in PyTorch | `src/audio.rs` | BSD-2-Clause |
| [Demucs](https://github.com/facebookresearch/demucs), Copyright (c) Meta Platforms, Inc. and affiliates | Demucs's spectrogram and its inverse (`spectro`, `ispectro`, `HTDemucs._spec`, `_ispec`) | `src/models.rs` | MIT |

## Models velvet-align runs

velvet-align bundles no models. It downloads these the first time they're needed and checks each against a pinned
SHA-256 (`src/download.rs`). `models/export_onnx.py` (MIT) converts them from Meta's own checkpoints, and
`models/publish.py` publishes the conversion with its license and notices (see [models/README.md](models/README.md)).

| Model | Used for | License |
| --- | --- | --- |
| `htdemucs` (Meta), ONNX conversion by [StemSplitio/htdemucs-onnx](https://huggingface.co/StemSplitio/htdemucs-onnx) | the vocal stem | Code MIT; the weights' license is not clear (Demucs's README: trained on MUSDB HQ, which holds research-only tracks, and 800 more songs) |
| [`facebook/wav2vec2-large-robust-ft-libri-960h`](https://huggingface.co/facebook/wav2vec2-large-robust-ft-libri-960h) (Meta), ONNX conversion by `darjusul/wav2vec2-ONNX-collection` | letter probabilities for forced alignment | Apache-2.0 |
| CLAP (LAION) and the research set (CLAP2, BEATs, MusicFM), optional sound embeddings | `--features` | Apache-2.0, MIT; notices in [licenses/](licenses/) |

## Methods

velvet-align implements these published methods itself; no code is taken from their authors.

- YIN pitch estimation (de Cheveigné and Kawahara, 2002), for the vocal melody and voice statistics.
- Krumhansl-Schmuckler key finding (Krumhansl, 1990), for the Key of C melody.
- CTC forced alignment (Graves et al., 2006), for the syllable timing.
- EBU R128 loudness, measured with the [ebur128](https://crates.io/crates/ebur128) crate.

## Data

- [CMUdict](https://github.com/cmusphinx/cmudict) (BSD-2-Clause), read from a file you supply (`--cmudict`) for
  syllable counts. Not bundled.
- [MusicBrainz](https://musicbrainz.org) core data (CC0), asked for recording IDs and works, or read from a local
  mirror.
- The public domain songs the tests use (words from Wikisource, recordings from Wikimedia Commons) are downloaded,
  never committed; `tests/public_domain/songs.json` names each source.

## Libraries

velvet-align compiles in Rust crates under permissive licenses (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0,
CDLA-Permissive-2.0), and [Symphonia](https://github.com/pdeljanov/Symphonia) (MPL-2.0) for decoding audio. The
models run in [ONNX Runtime](https://github.com/microsoft/onnxruntime) (Microsoft, MIT). `cargo license` lists every
crate and version; an app that ships velvet-align should ship each crate's license text too (staff-kit's
`scripts/build-velvet-align.sh` writes them all to `THIRD_PARTY_LICENSES.txt`).

## Not used

When `fpcalc` (Chromaprint's own program, LGPL-2.1) is on the PATH, timing runs it as a separate program, so timing file
names stay the same as before; it is never linked or bundled. The AcoustID web service is free only for non-commercial
use, so velvet-align never calls it.
