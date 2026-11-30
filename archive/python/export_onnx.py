"""Exports the two models velvet-align runs into ONNX, once, for the Rust tool (src/models.rs):

- wav2vec2.onnx + wav2vec2.json: facebook/wav2vec2-large-960h-lv60-self, ``input_values`` [1, samples] ->
  ``logits`` [1, frames, vocabulary], and its vocabulary.
- htdemucs.onnx + htdemucs.json: Demucs's htdemucs network between its spectrogram and the inverse
  (``mix`` [1, 2, L], ``mag`` [1, 4, F, T] -> ``spec`` [1, S, 4, F, T], ``wave`` [1, S, 2, L]); ONNX has no complex
  numbers or inverse STFT, so the Rust tool does those as Demucs does.

Then it checks each export against PyTorch on noise: ONNX Runtime against the PyTorch module, and for Demucs the
whole model (spectrogram, network, inverse) against ``model(mix)``.

    pip install torch torchaudio "transformers<5" demucs onnx onnxruntime
    python archive/python/export_onnx.py ~/Library/Application\\ Support/velvet-align/models

The weights stay under their own licenses (wav2vec2: Apache-2.0; htdemucs: MIT); see the README."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ACOUSTIC_MODEL = "facebook/wav2vec2-large-960h-lv60-self"
SEPARATOR = "htdemucs"
SAMPLE_RATE = 16000
OPSET = 17


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export(module: torch.nn.Module, inputs: tuple, path: Path, input_names: list[str], output_names: list[str],
           dynamic_axes: dict | None = None) -> None:
    # The transformers' fused attention (the fast path in eval mode) has no ONNX form; the plain one does the same.
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    kwargs = dict(input_names=input_names, output_names=output_names, opset_version=OPSET, do_constant_folding=True,
                  dynamic_axes=dynamic_axes or {})
    try:
        torch.onnx.export(module, inputs, str(path), dynamo=False, **kwargs)
    except TypeError:  # torch before 2.5 has no dynamo argument
        torch.onnx.export(module, inputs, str(path), **kwargs)


def wav2vec2(out: Path, model=None, vocabulary: dict | None = None, normalize: bool = True) -> dict:
    """The export; a given model and vocabulary instead of the pretrained ones (the tests use an untrained one)."""
    if model is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        processor = Wav2Vec2Processor.from_pretrained(ACOUSTIC_MODEL)
        model = Wav2Vec2ForCTC.from_pretrained(ACOUSTIC_MODEL)
        vocabulary = processor.tokenizer.get_vocab()
        normalize = bool(processor.feature_extractor.do_normalize)
    model = model.eval()

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_values):
            return self.model(input_values).logits

    path = out / "wav2vec2.onnx"
    example = torch.randn(1, SAMPLE_RATE * 3)
    with torch.no_grad():
        export(Logits().eval(), (example,), path, ["input_values"], ["logits"],
               {"input_values": {1: "samples"}, "logits": {1: "frames"}})
    meta = {"model": ACOUSTIC_MODEL, "vocabulary": vocabulary, "sample_rate": SAMPLE_RATE, "frame_seconds": 0.02,
            "normalize": normalize}

    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    test = torch.randn(1, SAMPLE_RATE * 7)
    with torch.no_grad():
        expected = model(test).logits.numpy()
    got = session.run(["logits"], {"input_values": test.numpy()})[0]
    error = float(np.abs(expected - got).max())
    print(f"wav2vec2: {got.shape}, largest difference from PyTorch {error:.2e}")
    assert got.shape == expected.shape and error < 1e-2, error
    meta["sha256"] = sha256(path)
    return meta


def htdemucs(out: Path, model=None) -> dict:
    """The export; a given HTDemucs instead of the pretrained one (the tests use an untrained one)."""
    if model is None:
        from demucs.pretrained import get_model

        bag = get_model(SEPARATOR)
        models = getattr(bag, "models", [bag])
        assert len(models) == 1, "the Rust tool runs one model, as htdemucs is"
        model = models[0]
    model = model.eval()
    assert model.cac and model.use_train_segment, "the Rust tool does htdemucs's complex-as-channels spectrogram"
    length = int(model.segment * model.samplerate)

    class Core(torch.nn.Module):
        """HTDemucs.forward with the spectrogram handed in and the inverse left out: the same code, with _spec,
        _magnitude, _mask and _ispec replaced, so nothing of the network is copied here."""

        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, mix, mag):
            captured = {}

            def ispec(z, n):
                captured["spec"] = z
                return torch.zeros(z.shape[0], z.shape[1], 2, n, dtype=mix.dtype)

            m = self.model
            m._spec = lambda x: None
            m._magnitude = lambda z: mag
            m._mask = lambda z, x: x
            m._ispec = ispec
            try:
                wave = m(mix)
            finally:
                for name in ("_spec", "_magnitude", "_mask", "_ispec"):
                    m.__dict__.pop(name, None)
            return captured["spec"], wave

    def spectrogram(mix):
        z = model._spec(mix)
        return model._magnitude(z), z

    mix = torch.randn(1, 2, length) * 0.1
    with torch.no_grad():
        mag, z = spectrogram(mix)
        path = out / "htdemucs.onnx"
        export(Core().eval(), (mix, mag), path, ["mix", "mag"], ["spec", "wave"])
        full = model(mix).numpy()

    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    spec, wave = session.run(["spec", "wave"], {"mix": mix.numpy(), "mag": mag.numpy()})
    with torch.no_grad():
        rebuilt = model._ispec(model._mask(z, torch.from_numpy(spec)), length) + torch.from_numpy(wave)
    error = float(np.abs(rebuilt.numpy() - full).max())
    print(f"htdemucs: spec {spec.shape}, wave {wave.shape}, largest difference from model(mix) {error:.2e}")
    assert error < 1e-3, error
    return {"model": SEPARATOR, "sample_rate": model.samplerate, "segment_length": length,
            "sources": list(model.sources), "nfft": model.nfft, "hop": model.hop_length, "sha256": sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="the models folder (velvet-align --models, or VELVET_ALIGN_MODELS_DIR)")
    parser.add_argument("--only", choices=["wav2vec2", "htdemucs"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, make in (("wav2vec2", wav2vec2), ("htdemucs", htdemucs)):
        if args.only and args.only != name:
            continue
        meta = make(args.out)
        (args.out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {args.out / (name + '.onnx')} and {name}.json")


if __name__ == "__main__":
    main()
