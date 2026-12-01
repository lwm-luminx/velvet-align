#!/bin/sh
# Uploads velvet-align's ONNX models to Hugging Face. Run on the M3 from the folder that holds wav2vec2.onnx,
# wav2vec2.json, htdemucs.onnx and htdemucs.json (the exports made 2026-11-30 in ~/Desktop/velvet-align-test).
#
#   hf auth login                       # you type your Hugging Face token (write access)
#   sh models/upload.sh <models-folder> [<repo>]     (default repo: lwm-luminx/velvet-align-models)
set -eu
models=${1:?the folder with wav2vec2.onnx, wav2vec2.json, htdemucs.onnx and htdemucs.json}
repo=${2:-lwm-luminx/velvet-align-models}
here=$(CDPATH= cd -P -- "$(dirname -- "$0")" && pwd -P)
command -v hf >/dev/null 2>&1 || { echo "Install the Hugging Face CLI first: brew install huggingface-cli" >&2; exit 1; }
cd "$models"
for f in wav2vec2.onnx wav2vec2.json htdemucs.onnx htdemucs.json; do [ -s "$f" ] || { echo "missing $f in $models" >&2; exit 1; }; done
shasum -a 256 wav2vec2.onnx wav2vec2.json htdemucs.onnx htdemucs.json | tee SHA256SUMS
cp "$here/MODEL_CARD.md" README.md
hf repo create "$repo" --repo-type model 2>/dev/null || true     # fine if it already exists
hf upload "$repo" . . --include "wav2vec2.onnx" --include "wav2vec2.json" --include "htdemucs.onnx" --include "htdemucs.json" \
    --include "README.md" --include "SHA256SUMS" --commit-message "velvet-align models (ONNX), exported 2026-11-30"
for f in wav2vec2.onnx wav2vec2.json htdemucs.onnx htdemucs.json; do
    printf '%s %s\n' "$f" "$(stat -f %z "$f")"
done
echo "Done: https://huggingface.co/$repo"
