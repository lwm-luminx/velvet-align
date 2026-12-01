---
license: apache-2.0
tags:
- onnx
- forced-alignment
- lyrics
- source-separation
- wav2vec2
- demucs
library_name: onnxruntime
---

# velvet-align models (ONNX)

These are the two models that [velvet-align](https://github.com/lwm-luminx/velvet-align) (MIT) runs in ONNX Runtime to time sung lyrics syllable by syllable. Velvet Display and Arbiter download them from here.

| File | What it is | License |
|---|---|---|
| `wav2vec2.onnx`, `wav2vec2.json` | [facebook/wav2vec2-large-960h-lv60-self](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self) (Meta): per-frame letter probabilities. The JSON holds its vocabulary and settings. | Apache-2.0 |
| `htdemucs.onnx`, `htdemucs.json` | Hybrid Transformer Demucs, `htdemucs` (Meta, [facebookresearch/demucs](https://github.com/facebookresearch/demucs)): the vocal stem. Only the network is exported; velvet-align does the STFT, the iSTFT and the overlap-add in Rust. | MIT, Copyright (c) Meta Platforms, Inc. and affiliates |

The models were exported unchanged from the original weights with velvet-align's [`archive/python/export_onnx.py`](https://github.com/lwm-luminx/velvet-align/tree/main/archive/python). Checked against PyTorch on an M3, 2026-11-30: wav2vec2 differs by at most 5.6e-4, htdemucs by at most 4.6e-5.

The SHA-256 of each file is in `SHA256SUMS`.
