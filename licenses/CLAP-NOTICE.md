# CLAP audio embeddings

Original model: LAION `larger_clap_music_and_speech`, Apache License 2.0.
https://huggingface.co/laion/larger_clap_music_and_speech

ONNX conversion: DeafBoyAudio/audio-compass-models, revision
`87f9d2130630e66e90f32d039c48502e90c22c4e`, Apache License 2.0 for CLAP.
https://huggingface.co/DeafBoyAudio/audio-compass-models

The converter embedded the log-mel frontend, exported the audio projection and L2
normalization, and dynamically quantized weights to int8 (frontend stays float32).
Velvet-align does not modify the weights. It decodes/resamples audio in Rust,
uses the export's repeatpad policy, and averages three ten-second windows before
L2-normalizing the result. This differs from a single-clip embedding.

Pinned file: `clap_audio.onnx`, 82,027,689 bytes.
SHA-256: `6e1bb909c2e8880e0714f97c075a3661f710cf020795de0f317d16bd502666bc`.
Preprocessing specification: `clap_config.json` at the same revision,
SHA-256 `67a68c87a229545b39fdf0850f242762b0ae22530aa3eb7f20047ae80c5b6c13`.

The full upstream license is retained in `LICENSE-CLAP` beside this notice.
Retain it and this attribution when redistributing the downloaded model.

Citation: Wu, Chen, Zhang, Hui, Berg-Kirkpatrick, Dubnov. *Large-scale Contrastive
Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation*.
ICASSP 2023. https://arxiv.org/abs/2211.06687
