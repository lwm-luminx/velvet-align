# Audio features and model research

## Audio features and model research

The combined Rust pipeline runs feature extraction, lyric alignment, and melody extraction:

```sh
velvet-align --folder "$HOME/Music/Velvet Lossless" --all --sound-models all --models /path/to/research/models
```

Use `--features-only` to extract audio features without looking up lyrics. Use `--no-embeddings` for DSP alone, and `--no-separate` to measure the mix without downloading/running Demucs. Features include estimated tempo/beat grid, onsets, EBU R128 loudness, spectral statistics, and pitch/key estimates. The beat grid is a DSP estimate, not a trained downbeat detector.

`--sound-models clap2,beats,musicfm,clap` selects independent, versioned ONNX embeddings. `all` selects all four. BEATs is the **provisional default**, based on a small local research comparison; see [research results and setup](https://github.com/lwm-luminx/velvet-align/blob/main/docs/AUDIO_RESEARCH.md). BEATs and MusicFM require the locally exported artifacts; CLAP and CLAP2 have pinned downloads. The runtime and audio preprocessing are Rust; the optional developer export script uses Python once to produce ONNX files.

Results are saved under the output directory's `Features/` folder. Unchanged successful features are cached independently of lyric timing. Partial model successes survive failures and retries. `--force` recomputes them. This pipeline produces audio features and embeddings; it does not implement lyric-topic embeddings, prose summaries, or AudienceKit worker reporting.
