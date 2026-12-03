# velvet-align 0.5.0

macOS Apple Silicon release.

## Changes

- One resumable command for audio features, lyric alignment, and melody (`--all`); feature-only and DSP-only modes are available.
- Native Rust preprocessing and ONNX inference for CLAP2, BEATs, MusicFM, and the CLAP baseline. BEATs is the provisional default from the documented small-library comparison.
- Tempo, estimated beat grid, onsets, loudness, spectral statistics, and original vocal/bass pitch contours. Bass extraction requires separation.
- Per-syllable `originalMidi` and `originalNote` alongside C-key `midi` and `note`, with the detected key and transposition recorded. Melody cache versioning regenerates older timings missing originals.
- Fresh bass/rhythm metadata is attached to timing documents. Sidecars retain `beatTimes` and add `beats`; unknown meter and downbeats stay null/empty.
- Independent feature caching, partial-model retry, and per-track error handling.

## Run against local Apple Music media

```sh
caffeinate -i ./bin/velvet-align \
  --folder "$HOME/Music/Music/Media.localized" \
  --all --sound-models all \
  --models /path/to/research/models \
  --out "$HOME/Library/Containers/com.audiencekit.Velvet/Data/Library/Application Support/Velvet Display/Timing"
```

The media must be locally available and decodable; this does not read cloud-only tracks or decrypt protected subscription downloads. Alignment needs an existing lyric source. Features can still be extracted without lyrics.

## Distribution and integration

The CLI and native-library archives include license notices and documentation. ONNX models and private sample results/audio are excluded. BEATs and MusicFM require the locally exported model artifacts; CLAP variants and alignment models have download support. Runtime inference requires no Python. Optional developer export scripts remain Python.

Companion Swift metadata and Velvet Display changes are required for the new UI integration. This CLI archive does not install or update the Velvet macOS app. Its updated loader is required to read feature sidecars alongside TTML. JSON retains note metadata; TTML exports remain lyric/timing documents.

The CLI is not a notarized macOS application. See AUDIO_RESEARCH.md for model provenance, measurements, and limitations.
