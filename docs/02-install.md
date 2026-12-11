# Install

## Install

```sh
brew install chromaprint                   # optional fpcalc for recording fingerprints
cargo install velvet-align                 # from crates.io; or --git https://github.com/lwm-luminx/velvet-align
```

As a Rust library: `cargo add velvet-align` (add `default-features = false` to leave out the models and audio decoding).

The models (1.6 GB) are downloaded from Hugging Face into `~/Library/Application Support/velvet-align/models` the first time a song is timed (or into `--models`, or `VELVET_ALIGN_MODELS_DIR`).

## Models

The models folder holds four files: `wav2vec2.onnx` and `wav2vec2.json`, and `htdemucs.onnx` and `htdemucs.json`. velvet-align downloads the two ONNX files, checks each against the SHA-256 pinned in `src/download.rs`, and writes the JSON beside it. Both are ONNX conversions of Meta's original weights, made by others and checked against the PyTorch originals before they were pinned:

| File | Model | Converted by | Checked against PyTorch |
| --- | --- | --- | --- |
| `wav2vec2.onnx` (1.26 GB) | [`facebook/wav2vec2-large-robust-ft-libri-960h`](https://huggingface.co/facebook/wav2vec2-large-robust-ft-libri-960h) | [`darjusul/wav2vec2-ONNX-collection`](https://huggingface.co/darjusul/wav2vec2-ONNX-collection) | the same letter in every frame; logits within 5.7e-3 |
| `htdemucs.onnx` (316 MB) | `htdemucs` ([facebookresearch/demucs](https://github.com/facebookresearch/demucs)) | [`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx) | within 1.2e-4 of `model(mix)` |

The wav2vec2 model is the "robust" one: pretrained on noisy and varied speech (Libri-Light, Common Voice, Switchboard, Fisher) as well as audiobooks, then fine-tuned on LibriSpeech. On an 1894 cylinder recording it was about 11 times as confident as `wav2vec2-large-960h-lv60-self`, the model velvet-align used before, and as good on clean speech.

An app can download the two ONNX files itself (Velvet Display and Arbiter do, to show progress): an ONNX file without its JSON whose SHA-256 is the pinned one is taken as it is, and velvet-align writes its JSON. A folder that holds the earlier exports of `wav2vec2-large-960h-lv60-self` and `htdemucs` is brought up to date. A folder whose JSON names another model is left alone, and `VELVET_ALIGN_NO_DOWNLOAD=1` uses the folder as it is, never downloading. `models/export_onnx.py` still exports the original PyTorch models (the JSON can rename the graph's input and output, and `htdemucs.json` without `"graph": "waveform"` means the network between Demucs's spectrogram and its inverse, which are then done in Rust):

```sh
python3 -m venv /tmp/export && /tmp/export/bin/pip install torch torchaudio "transformers<5" demucs onnx onnxruntime huggingface_hub
/tmp/export/bin/python models/export_onnx.py /path/to/models
```

## ONNX Runtime

The default build statically links ONNX Runtime using the `ort` crate's downloaded native binaries. The macOS arm64 release needs no separate Homebrew ONNX Runtime installation or Python interpreter. Audio model weights are separate files. The models run on the CPU by default. `--device coreml` is available for the alignment model; Demucs and the research embedding backends use the CPU.

## Build options

`cargo build --release` builds `velvet-align` and the library (`libvelvet_align.a` and `libvelvet_align.dylib`). Features: `models` (on by default: ONNX Runtime and audio decoding; without it the tool can identify, find words and `--dry-run`, but not time) and `mirror` (a local MusicBrainz mirror over PostgreSQL, `--musicbrainz-dsn`).
