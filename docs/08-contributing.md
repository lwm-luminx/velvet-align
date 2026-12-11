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

The end-to-end run times each public domain recording against the vocal stem and the whole mix, and checks that the lines come in order, at least 80% of them unflagged. A song with `reference.line_starts` in songs.json (measured by ear) is also checked to within half a second. To add a song, add its Wikisource page and Commons file to songs.json, then `cargo run --example fetch_public_domain -- --pin` and review the diff.

To check the Rust tool against the Python one on the same song, time it with both and compare: `python archive/python/compare_timing.py python.json rust.json`.
