"""Converts the two models velvet-align runs from Meta's own PyTorch checkpoints into ONNX, for the Rust tool
(src/models.rs). This is the conversion behind the files Love Wins Media publishes on Hugging Face (models/publish.py);
it is MIT licensed like the rest of velvet-align, so anyone can repeat it and check the files are what they say.

- wav2vec2.onnx + wav2vec2.json: facebook/wav2vec2-large-robust-ft-libri-960h at a recorded Hugging Face revision,
  ``input`` [1, samples] -> ``output`` [1, frames, vocabulary] (logits), and its vocabulary.
- htdemucs.onnx + htdemucs.json: Demucs's htdemucs network between its spectrogram and the inverse
  (``mix`` [1, 2, L], ``mag`` [1, 4, F, T] -> ``spec`` [1, S, 4, F, T], ``wave`` [1, S, 2, L]); ONNX has no complex
  numbers or inverse STFT, so the Rust tool does those as Demucs does.

Nothing is retrained or changed: the weights are traced as they are. Each export is checked against PyTorch on noise
(ONNX Runtime against the PyTorch module, and for Demucs the whole model against ``model(mix)``), and each JSON
records where the weights came from (repository and revision, or checkpoint URL and SHA-256) and the tool versions.

    pip install torch torchaudio "transformers<5" demucs onnx onnxruntime huggingface_hub
    python models/export_onnx.py ~/Library/Application\\ Support/velvet-align/models

The weights stay under their own terms. wav2vec2: Apache-2.0 (Meta's model card). htdemucs: Demucs's code is MIT,
but its README says the license of the trained weights is not clear (MUSDB holds some research-only tracks), so
don't redistribute htdemucs.onnx without deciding that first. See models/README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ACOUSTIC_MODEL = "facebook/wav2vec2-large-robust-ft-libri-960h"
# Meta's htdemucs checkpoint, as demucs.pretrained fetches it (the name's second half is the start of its SHA-256).
SEPARATOR_CHECKPOINT = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"
SEPARATOR = "htdemucs"
SAMPLE_RATE = 16000
OPSET = 17


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tools() -> dict:
    """The versions that made an export, so it can be repeated."""
    import importlib.metadata as m

    versions = {}
    for name in ("torch", "transformers", "demucs", "onnx", "onnxruntime"):
        try:
            versions[name] = m.version(name)
        except m.PackageNotFoundError:
            pass
    versions["opset"] = OPSET
    return versions


def resolve_revision(repository: str, revision: str | None) -> str:
    """The commit a Hugging Face revision (a branch, tag or commit; main when None) points at now."""
    from huggingface_hub import HfApi

    return HfApi().model_info(repository, revision=revision or "main").sha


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


def wav2vec2(out: Path, model=None, vocabulary: dict | None = None, normalize: bool = True,
             revision: str | None = None) -> dict:
    """The export; a given model and vocabulary instead of the pretrained ones (the tests use an untrained one).
    `revision` pins the Hugging Face commit; when None, main's commit at the time is used and recorded."""
    provenance = {"untrained": True}
    if model is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        commit = resolve_revision(ACOUSTIC_MODEL, revision)
        processor = Wav2Vec2Processor.from_pretrained(ACOUSTIC_MODEL, revision=commit)
        model = Wav2Vec2ForCTC.from_pretrained(ACOUSTIC_MODEL, revision=commit)
        provenance = {"repository": f"https://huggingface.co/{ACOUSTIC_MODEL}", "revision": commit,
                      "license": "Apache-2.0"}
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
        # "input" and "output", as in the conversion velvet-align pinned before, so its JSON stays the same.
        export(Logits().eval(), (example,), path, ["input"], ["output"],
               {"input": {1: "samples"}, "output": {1: "frames"}})
    meta = {"model": ACOUSTIC_MODEL, "vocabulary": vocabulary, "sample_rate": SAMPLE_RATE, "frame_seconds": 0.02,
            "normalize": normalize, "input": "input", "output": "output", "provenance": provenance, "tools": tools()}

    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    test = torch.randn(1, SAMPLE_RATE * 7)
    with torch.no_grad():
        expected = model(test).logits.numpy()
    got = session.run(["output"], {"input": test.numpy()})[0]
    error = float(np.abs(expected - got).max())
    same = float((expected.argmax(-1) == got.argmax(-1)).mean())
    print(f"wav2vec2: {got.shape}, largest difference from PyTorch {error:.2e}, same letter in {same:.1%} of frames")
    assert got.shape == expected.shape and error < 1e-2, error
    meta["check"] = {"largest_difference": error, "same_letter": same}
    meta["sha256"] = sha256(path)
    return meta


def htdemucs(out: Path, model=None) -> dict:
    """The export; a given HTDemucs instead of the pretrained one (the tests use an untrained one)."""
    provenance = {"untrained": True}
    if model is None:
        from demucs.pretrained import get_model

        bag = get_model(SEPARATOR)
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / SEPARATOR_CHECKPOINT.rsplit("/", 1)[1]
        provenance = {"checkpoint": SEPARATOR_CHECKPOINT,
                      "checkpoint_sha256": sha256(checkpoint) if checkpoint.is_file() else None,
                      "code_license": "MIT", "weights_license": "unclear (see Demucs's README)"}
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
            "sources": list(model.sources), "nfft": model.nfft, "hop": model.hop_length, "provenance": provenance,
            "tools": tools(), "check": {"largest_difference": error}, "sha256": sha256(path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="the models folder (velvet-align --models, or VELVET_ALIGN_MODELS_DIR)")
    parser.add_argument("--only", choices=["wav2vec2", "htdemucs"])
    parser.add_argument("--revision", help="the facebook/wav2vec2 commit to convert (default: main's, recorded)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    makers = {"wav2vec2": lambda out: wav2vec2(out, revision=args.revision), "htdemucs": htdemucs}
    for name, make in makers.items():
        if args.only and args.only != name:
            continue
        meta = make(args.out)
        (args.out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {args.out / (name + '.onnx')} and {name}.json")


if __name__ == "__main__":
    main()
