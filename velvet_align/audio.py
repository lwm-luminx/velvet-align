"""The models, on this Mac: Demucs for the vocal stem, a wav2vec2 character model for per-frame letter probabilities.
PyTorch runs both on Apple Silicon's GPU (Metal, "mps") when it can. Needs ``velvet-align[align]``; imported only
when aligning, so the rest of the tool works without PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
ACOUSTIC_MODEL = "facebook/wav2vec2-large-960h-lv60-self"
SEPARATOR = "htdemucs"
# wav2vec2 gives a frame every 20 ms.
FRAME_SECONDS = 0.02
CHUNK_SECONDS = 30


def device(requested: str = "auto") -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load(path: Path):
    """The file as a float tensor (channels x samples) and its sample rate: soundfile for what libsndfile reads (WAV,
    AIFF, FLAC, MP3, Ogg), else torchaudio, which newer releases hand to TorchCodec (for AAC/ALAC .m4a)."""
    import torch

    try:
        import soundfile

        data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), rate
    except Exception:
        import torchaudio

        waveform, rate = torchaudio.load(str(path))
        return waveform, rate


def vocals(path: Path, on: str) -> np.ndarray:
    """The vocal stem, mono at 16 kHz: the backing track out of the way of the alignment."""
    import torch
    import torchaudio
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(SEPARATOR)
    model.eval()
    waveform, rate = load(path)
    if rate != model.samplerate:
        waveform = torchaudio.functional.resample(waveform, rate, model.samplerate)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    waveform = waveform[:2]
    reference = waveform.mean(0)
    mean, std = reference.mean(), reference.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((waveform - mean) / std)[None].to(on), device=on, split=True, overlap=0.25,
                              progress=False)[0]
    stem = sources[model.sources.index("vocals")].cpu() * std + mean
    mono = torchaudio.functional.resample(stem.mean(0, keepdim=True), model.samplerate, SAMPLE_RATE)[0]
    return mono.numpy().astype(np.float32)


def mixed(path: Path) -> np.ndarray:
    """The whole mix, mono at 16 kHz, for when separation is off."""
    import torchaudio

    waveform, rate = load(path)
    return torchaudio.functional.resample(waveform.mean(0, keepdim=True), rate, SAMPLE_RATE)[0].numpy()


class Characters:
    """Per-frame log probabilities of the model's letters (upper case A-Z, apostrophe, "|" between words)."""

    def __init__(self, on: str):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.torch = torch
        self.on = on
        self.processor = Wav2Vec2Processor.from_pretrained(ACOUSTIC_MODEL)
        self.model = Wav2Vec2ForCTC.from_pretrained(ACOUSTIC_MODEL).to(on).eval()
        vocabulary = self.processor.tokenizer.get_vocab()
        self.vocabulary = vocabulary
        self.blank = vocabulary.get("<pad>", 0)

    def token(self, character: str) -> int | None:
        if character == " ":
            return self.vocabulary.get("|")
        return self.vocabulary.get(character.upper())

    def log_probs(self, audio: np.ndarray) -> np.ndarray:
        """Frames x vocabulary, in 30-second chunks."""
        torch = self.torch
        chunks = []
        step = CHUNK_SECONDS * SAMPLE_RATE
        for start in range(0, max(1, len(audio)), step):
            piece = audio[start:start + step]
            if len(piece) < SAMPLE_RATE // 10:
                continue
            inputs = self.processor(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(self.on)
            with torch.no_grad():
                logits = self.model(inputs).logits[0]
            chunks.append(torch.log_softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, len(self.vocabulary)), dtype=np.float32)
