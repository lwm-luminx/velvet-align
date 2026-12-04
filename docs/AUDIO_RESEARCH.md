# Audio embedding research

Four independent backends are available through `--sound-models all`: CLAP2 medium AudioXL, BEATs iter3+ AS2M, MusicFM MSD layer 7, and CLAP music-and-speech as a baseline. Vectors from different backends must not be compared directly. Each output records its model identifier, artifact hash, dimensions, sampled windows, and timings.

## Provisional default

BEATs is the initial default for this library. A local CPU run measured 12 recordings, using ten-second excerpts at the beginning, middle, and end. No audio was uploaded. Each model ran in its own process; wall time includes decoding, model loading, and inference, but excludes vocal separation, pitch analysis, and lyric alignment.

| Backend | Same-recording window retrieval | Broad-group nearest neighbor | Wall seconds | Peak RSS GiB |
| --- | ---: | ---: | ---: | ---: |
| CLAP2 | 7/36 | 10/12 | 24.76 | 1.44 |
| BEATs | 17/36 | 11/12 | 17.59 | 1.69 |
| MusicFM | 13/36 | 10/12 | 16.74 | 2.40 |
| CLAP | 15/36 | 10/12 | 15.18 | 1.44 |

Window retrieval finds the nearest other window by cosine similarity and counts matches to the same recording. Broad groups were manually assigned R&B versus theatrical recordings (six each). These are small, subjective proxy measurements, not a general quality benchmark or an evaluation of text search. Expand to a representative, labeled holdout before treating the default as settled. CLAP2 may still be preferable for audio-to-text tasks; text towers are not included here.

## Runtime artifacts

Place `beats.onnx`, `musicfm.onnx`, `clap_audio.onnx`, and `clap2_audio.onnx` in the directory passed to `--models`. The Rust loader checks the pinned SHA-256 hashes in `src/download.rs`. CLAP variants can download automatically; BEATs and MusicFM are local research exports and are not published by this change. See [model provenance](../licenses/RESEARCH-MODELS-NOTICE.md).

The runtime requires no Python. BEATs preprocessing is a native Kaldi-compatible filterbank; MusicFM uses the checkpoint's exact rounded window/filter buffers, bundled in `src/features/musicfm_frontend.json`. CLAP frontends are inside their ONNX graphs. BEATs yields 768 dimensions; MusicFM 1024; CLAP2 640; CLAP 512. Each ten-second window and the pooled recording vector are L2-normalized.

## Repeating the comparison

```sh
cargo build --release --example compare_embeddings
for model in clap2 beats musicfm clap; do
  target/release/examples/compare_embeddings --folder /path/to/sample-audio \
    --models /path/to/research/models --model "$model" --limit 12 --out "$model.json"
done
VELVET_CLAP_TEST_MODELS=/path/to/research/models VELVET_ALIGN_NO_DOWNLOAD=1 \
  cargo test --lib features:: -- --ignored --nocapture
```

The example records per-window and pooled vectors and inference timings. Run each process separately when comparing peak memory. The real-model tests compare native frontends and complete BEATs/MusicFM inference against reference PyTorch arrays; they also check normalized, distinct outputs for all four models. Graph-only parity records are `beats-export.json` and `musicfm-export.json` in this directory. These numerical checks are not accuracy benchmarks.

## One-time developer export

`archive/python/research/export_embeddings.py` accepts `beats` or `musicfm`, `--sources`, and `--models`. The source directory must contain `beats/{BEATs.py,backbone.py,modules.py}` from the pinned Microsoft source and `musicfm/{model,modules}` from the pinned MusicFM source, plus `conformer-config.json` from `facebook/wav2vec2-conformer-rope-large-960h-ft`. The model directory must contain the source checkpoints named `beats.pt` and `musicfm.pt`, and MusicFM's `msd_stats.json`. Source revisions and checkpoint hashes are in the provenance notice.

The tested export environment used Python with torch 2.15.0, torchaudio 2.11.1, onnx 1.23.2, onnxruntime 1.32.0, transformers 4.38.2, numpy 2.5.5, and einops 0.8.2. Export uses opset 17, fixed ten-second inputs, CPU evaluation, and checks pooled cosine similarity above 0.9999 against PyTorch. It saves reference waveform, frontend, and output arrays. Different exporter versions may change graph hashes; review parity and update pins deliberately rather than bypassing verification.

The combined feature pipeline has been checked on real audio with all four models. Full Demucs plus wav2vec2 alignment is covered by existing integration fixtures, but was not rerun end to end with those downloaded production models during this research.

## Sing-along metadata integration

Feature version `velvet-native/spectral-flux-ebur128-yin-research/3` adds bass-stem YIN pitch (28–450 Hz). Separation must be enabled for bass; mix-only runs leave bass absent. Bass extraction currently requires a second Demucs pass. Both pitch contours use the recording's playback clock at 20 frames/second.

Rhythm now includes `beats` (with `beatTimes` retained for older consumers), nullable `beatsPerBar`, explicit `downbeats`, and the `mix`/`steady-grid` provenance. The current estimator does not identify meter or downbeats; these stay null/empty. The renderer draws beat ticks and only draws bar lines for explicit downbeats.

Fresh sidecar measurements are attached to newly written timing JSON and existing cached timing files during a library feature sweep. Velvet Display also loads `Timing/Features/*.json`, enriches venue TTML without changing its words/timing, and can attach measurements to estimated captions when no aligned timing exists. SDK decoding accepts both older sidecars with `beatTimes` and newer ones with `beats`, and older timing documents with integer meter.

Use the normal Velvet Display Timing output directory for the player to discover the files. A custom `--out` directory is a research export and is not automatically watched by the player. Existing version-2 feature files are recomputed on the next extraction to add bass. Model embeddings remain available for research; this does not invent mood/genre labels from uncalibrated vectors.

## Original notes and C-key annotations

With `--all` or `--melody`, syllables retain `originalMidi` (the fractional MIDI median before transposition) and `originalNote` (its rounded note name), alongside the existing C-key `midi` and `note`. The untransposed vocal/bass contours remain unchanged. `melody.detectedKey`, `transposeSemitones`, and `targetKey` describe the mapping. These are estimated representative pitches, not a full note-event transcription of every melisma.

The melody model identifier is now `key-c-yin-original/2`, so a resumed scan regenerates older melody timings instead of treating missing originals as complete. Old JSON still decodes with absent original fields. Swift decoding, caption transformations, and JSON re-encoding preserve both note sets and the mapping. JSON is the canonical metadata artifact; TTML exports remain lyric/timing documents.

## Cleaned vocal contour (0.6)

The 0.5 contour kept every YIN frame above a fixed RMS of 0.006. Demucs bleed in instrumental breaks (guitars, pads, backing vocals) is quiet but periodic and passed that floor, and lone 50 ms frames survived the 3-frame median, so Velvet drew notes where nobody sings and short blips between notes. 0.6 cleans the contour (`pitch::clean`, settings in `pitch::PitchConfig`):

| Stage | Default |
| --- | --- |
| Relative vocal floor | frames quieter than the song's 90th percentile voiced RMS minus 40 dB are unvoiced (absolute 0.006 kept) |
| Periodicity hysteresis | a run must reach YIN aperiodicity 0.22 somewhere; frames up to 0.35 continue it |
| Lyric line gate | with line timing, only frames from 0.25 s before a line to 0.60 s after it |
| Gap bridge | unvoiced gaps up to 2 frames (100 ms) filled when both sides are within 2 semitones |
| Octave fold and median | frames 10+ semitones off the run median folded by octaves; 5-frame median within each run |
| Minimum run | runs shorter than 3 frames (150 ms) dropped |

Per-syllable notes (`--melody`) now read the cleaned contour instead of a second YIN, and a syllable gets a note when at least 20% of it is voiced. Feature version is `.../yin-research/4`, the melody identifier `key-c-yin-original/3`, and voice stats `yin/2`, so resumed scans regenerate.

`cargo run --example pitch_stats -- old.json new.json` compares two timing files of the same song (off-lyric voiced frames, blips, in-lyric coverage, syllable notes, churn); `--reclean FILE...` estimates the line gate and run cleanup on existing files.

First Mac bake-off (8 songs, 2026-12-04) with a 30 dB floor and 0.20/0.30 hysteresis removed every off-lyric frame and blip but kept only 75% of in-lyric frames and 88% of syllable notes (Be Our Guest 64%). Re-cleaning 353 existing files with the line gate and run cleanup alone kept 100.8% of in-lyric frames, so the losses came from the loudness and periodicity stages; they were loosened to 40 dB and 0.22/0.35.
