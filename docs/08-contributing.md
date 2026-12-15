# Contributing

## Contributing

Issues and pull requests are welcome. Please keep copyrighted lyrics and audio out of issues, tests and fixtures: use made-up lines, or add a public domain song to `tests/public_domain/songs.json` by its source.

## Test

```sh
cargo test
```

The tests need no models: the aligner runs on made-up probabilities and a stand-in for the models. They use made-up lines, plus real public domain songs that are never committed: `tests/public_domain/songs.json` lists each song's source (words from Wikisource, recordings from Wikimedia Commons, US public domain) and its sha256, and `examples/fetch_public_domain.rs` downloads them into `tests/public_domain/.cache/`. Without them those tests pass without checking anything, and say so.

```sh
cargo run --example fetch_public_domain                    # words and recordings, checked against songs.json
cargo test                                                 # the model-free tests, public domain songs included
VELVET_ALIGN_MODELS=1 cargo test --release --test public_domain_models -- --nocapture   # end to end with the models
```

The end-to-end run times each public domain recording against the vocal stem and the whole mix, and checks line order and the configured clean-line floor. The default is 80%. The noisy Daisy Bell cylinder uses a zero floor and checks structure only. A song with `reference.line_starts` in songs.json (measured by ear) is also checked to within half a second. To add a song, add its Wikisource page and Commons file to songs.json, then `cargo run --example fetch_public_domain -- --pin` and review the diff.

To check the Rust tool against the Python one on the same song, time it with both and compare: `python archive/python/compare_timing.py python.json rust.json`.

### Onset accuracy

On macOS, build with `cargo build --release` and run `python3 tests/accuracy.py --no-separate --check`. The script uses local speech synthesis for 24 temporary clips with known word starts, repeated lines, varied pitch and tempo, and an optional backing tone. Every word has one syllable. These are regression tests for the acoustic pipeline. They cannot estimate accuracy on live or studio singing.

For a singing benchmark, run `python3 tests/accuracy.py --manifest /path/to/cases.json`. Supply recordings and lyrics you have permission to use, kept outside the repository. Paths are relative to the manifest. Each inner array contains the reference syllable starts in seconds for one sung line, in order. The first value also gives the line onset. Use plain text lyrics to avoid feeding reference times to the model.

```json
[{"audio":"take.wav","lyrics":"take.txt","starts":[[0.5,0.9,1.4],[2.0,2.6]]}]
```

The default runs vocal separation and automatic retry. Add `--no-separate` to score the whole mix alone. Missing lines or syllables fail the run. The optional `--check` gate requires median absolute syllable error at most 80 ms, 95th percentile at most 250 ms, at least 95% of line starts within 250 ms, and fewer than 1% of syllables off by more than one second.
