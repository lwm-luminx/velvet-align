# Third-party licenses

## Third-party licenses

Every project velvet-align ports code from, every model it runs and the data it reads are credited in [ACKNOWLEDGEMENTS.md](https://github.com/lwm-luminx/velvet-align/blob/main/ACKNOWLEDGEMENTS.md); the notices of the code it ports are in [LICENSE](https://github.com/lwm-luminx/velvet-align/blob/main/LICENSE).

velvet-align's own code is MIT. It bundles no models, audio or lyrics. Its Rust dependencies are all permissive (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0, CDLA-Permissive-2.0 for webpki-roots' certificate list) except these:

| Component | Used for | License |
| --- | --- | --- |
| Symphonia | decoding audio | MPL-2.0 (file-level copyleft: changes to its own files stay MPL; linking is fine) |
| ONNX Runtime (loaded at run time, not linked) | running the models | MIT |
| Demucs `htdemucs` weights (downloaded, not bundled) | the vocal stem | MIT |
| `facebook/wav2vec2-large-robust-ft-libri-960h` weights (downloaded, not bundled) | letter probabilities | Apache-2.0 |
| Chromaprint `fpcalc` (Homebrew, run as a separate program) | the recording's fingerprint | LGPL-2.1 |
| Chromaprint's MIT-licensed parts (chroma, filters, classifiers, compressor), ported to Rust in `src/chromaprint.rs` | the in-process fingerprint (`velvet_align_fingerprint`) | MIT, Copyright (C) 2010-2016 Lukas Lalinsky (notice in `LICENSE`); its LGPL resampler is not ported |
| CMUdict dictionary file (optional, `--cmudict`) | syllable counts | BSD-2-Clause |
| PyTorch, transformers, Demucs (only to export the models, `models/`) | making the ONNX files | BSD-style, Apache-2.0, MIT |

The Python tool's GPL extras (mutagen for tags, the cmudict package) are gone: tags are read with lofty (MIT/Apache-2.0), and CMUdict is read from its dictionary file. `cargo license` lists every dependency. The AcoustID web service is free only for non-commercial use, so velvet-align never calls it. MusicBrainz data is CC0 (core data).
