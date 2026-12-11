"""Checks the Rust model pipeline against PyTorch with untrained models, so it needs no model downloads: exports a
small random htdemucs and wav2vec2 with export_onnx.py, runs the Rust side (examples/model_pipeline.rs) on the same
input, and compares Demucs's separated vocals (apply_model, split, overlap 0.25), wav2vec2's log probabilities (30 s
chunks, normalized) and torchaudio's resampler.

    pip install torch torchaudio "transformers<5" demucs onnx onnxruntime soundfile
    ORT_DYLIB_PATH=.../libonnxruntime.so python archive/python/check_untrained.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchaudio

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "models"))
import export_onnx  # noqa: E402


def rust(*args: str) -> None:
    subprocess.run(["cargo", "run", "-q", "--release", "--example", "model_pipeline", "--", *args], cwd=ROOT,
                   check=True)


def read(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32)


def demucs(folder: Path) -> float:
    from demucs.apply import apply_model
    from demucs.htdemucs import HTDemucs

    model = HTDemucs(sources=["drums", "bass", "other", "vocals"], segment=4, depth=4, channels=16, t_layers=2)
    meta = export_onnx.htdemucs(folder, model)
    (folder / "htdemucs.json").write_text(json.dumps(meta))
    rate = model.samplerate
    t = np.arange(int(rate * 11.3)) / rate
    noise = np.random.default_rng(1).standard_normal((2, len(t))) * 0.05
    mix = (np.stack([0.3 * np.sin(2 * np.pi * 220 * t), 0.3 * np.sin(2 * np.pi * 330 * t)]) + noise).astype(np.float32)
    soundfile.write(folder / "mix.wav", mix.T, rate, subtype="FLOAT")
    with torch.no_grad():
        sources = apply_model(model, torch.from_numpy(mix)[None], shifts=0, split=True, overlap=0.25, progress=False)
    expected = sources[0, model.sources.index("vocals")].numpy().ravel()
    rust("demucs", str(folder), str(folder / "mix.wav"), str(folder / "vocals.f32"))
    return float(np.abs(read(folder / "vocals.f32") - expected).max())


def wav2vec2(folder: Path) -> float:
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}
    for c in "ETAONIHSRDLUMWCFGYPBVK'XJQZ":
        vocabulary[c] = len(vocabulary)
    config = Wav2Vec2Config(vocab_size=len(vocabulary), hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                            intermediate_size=128, do_stable_layer_norm=True, feat_extract_norm="layer")
    model = Wav2Vec2ForCTC(config).eval()
    meta = export_onnx.wav2vec2(folder, model, vocabulary, True)
    (folder / "wav2vec2.json").write_text(json.dumps(meta))
    audio = (0.2 * np.random.default_rng(2).standard_normal(16000 * 45)).astype(np.float32)
    audio.tofile(folder / "audio.f32")
    chunks = []
    for start in range(0, len(audio), 30 * 16000):
        piece = audio[start:start + 30 * 16000]
        x = (piece - piece.mean()) / np.sqrt(piece.var() + 1e-7)
        with torch.no_grad():
            chunks.append(torch.log_softmax(model(torch.from_numpy(x)[None]).logits[0], -1).numpy())
    rust("wav2vec2", str(folder), str(folder / "audio.f32"), str(folder / "logprobs.f32"))
    return float(np.abs(read(folder / "logprobs.f32") - np.concatenate(chunks).ravel()).max())


def resampler(folder: Path) -> float:
    tone = np.sin(np.arange(44100 * 2) * 0.05).astype(np.float32)
    soundfile.write(folder / "tone.wav", tone, 44100, subtype="FLOAT")
    expected = torchaudio.functional.resample(torch.from_numpy(tone)[None], 44100, 16000)[0].numpy()
    rust("resample", str(folder), str(folder / "tone.wav"), str(folder / "resampled.f32"), "16000")
    return float(np.abs(read(folder / "resampled.f32") - expected).max())


def main() -> int:
    torch.manual_seed(0)
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        for name, check, tolerance in (("demucs", demucs, 1e-4), ("wav2vec2", wav2vec2, 1e-4),
                                       ("resample", resampler, 1e-4)):
            folder = Path(tmp) / name
            folder.mkdir()
            error = check(folder)
            print(f"{name}: Rust and PyTorch differ by at most {error:.2e}")
            failed |= not error < tolerance
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
