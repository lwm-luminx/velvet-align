# The models, converted and published by Love Wins Media

velvet-align runs two of Meta's models through ONNX Runtime. Until now it downloaded ONNX conversions that other
people made and keep in their own Hugging Face accounts. These scripts make the conversion ourselves, from Meta's own
checkpoints, and publish it under Love Wins Media's Hugging Face organization (`lwm-luminx`), so the files can't
disappear from under the apps and anyone can repeat the conversion and check it.

- `export_onnx.py` converts the PyTorch checkpoints to ONNX, checks each against PyTorch, and records the exact
  checkpoint (Hugging Face revision, or checkpoint URL and SHA-256) and tool versions in the JSON beside it.
- `publish.py` makes one Hugging Face model repository per model, with the upstream LICENSE, a NOTICE saying the file
  was converted (format only, weights unchanged), and a model card, uploads it, and prints the pins for
  `src/download.rs`.

Both are MIT licensed, like the rest of velvet-align.

## Rights

| Model | Upstream | Weights' terms | Published here |
| --- | --- | --- | --- |
| wav2vec2 | [`facebook/wav2vec2-large-robust-ft-libri-960h`](https://huggingface.co/facebook/wav2vec2-large-robust-ft-libri-960h): pretrained on Libri-Light, CommonVoice, Switchboard and Fisher; fine-tuned on LibriSpeech 960h | Apache-2.0 (Meta's model card) | Yes: Apache-2.0 allows redistributing a modified form with the license, a notice of the change, and attribution |
| htdemucs | [facebookresearch/demucs](https://github.com/facebookresearch/demucs): trained on MUSDB HQ and 800 more songs | Code MIT; the README says the weights' license "is not clear" (MUSDB holds research-only tracks) | No: the apps keep downloading StemSplitio's conversion (Rick, 2026-12-11); a private backup only (`--backup-htdemucs`). `--include-htdemucs` exists if that changes |

## Publishing (on a Mac, once per model change)

1. Create the `lwm-luminx` organization on Hugging Face and a fine-grained token with write access to its repositories;
   `hf auth login` with it.
2. Convert:

   ```sh
   python3 -m venv /tmp/convert
   /tmp/convert/bin/pip install torch torchaudio "transformers<5" demucs onnx onnxruntime huggingface_hub
   /tmp/convert/bin/python models/export_onnx.py /tmp/velvet-align-models --only wav2vec2
   ```

3. Look first, then publish:

   ```sh
   /tmp/convert/bin/python models/publish.py /tmp/velvet-align-models --dry-run
   /tmp/convert/bin/python models/publish.py /tmp/velvet-align-models
   ```

4. Optional, only if Love Wins Media decides to: keep a private backup of htdemucs (the file velvet-align already
   downloaded, unchanged; never served). Not done for now (Rick, 2026-12-11: don't host htdemucs ourselves).

   ```sh
   /tmp/convert/bin/python models/publish.py /tmp/velvet-align-models --dry-run \
     --backup-htdemucs ~/Library/Application\ Support/velvet-align/models/htdemucs.onnx
   ```

5. Put the printed URL (pinned to the upload's revision), SHA-256 and size into `src/download.rs` and staff-kit's
   `swift/Sources/VelvetAlign/VelvetAlignModels.swift`, run the model tests, and release.
