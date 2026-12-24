# velvet-align

[![CI](https://github.com/lwm-luminx/velvet-align/actions/workflows/ci.yml/badge.svg)](https://github.com/lwm-luminx/velvet-align/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/velvet-align.svg)](https://crates.io/crates/velvet-align)
[![docs.rs](https://docs.rs/velvet-align/badge.svg)](https://docs.rs/velvet-align)
[![Guide](https://img.shields.io/badge/guide-lwm--luminx.github.io-0f766e)](https://lwm-luminx.github.io/velvet-align/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Times a song's lyrics syllable by syllable for [Velvet Display](https://audiencekit.com)'s sing-along captions. It runs on the venue's own Mac, using an audio file of the song that the venue owns. Nothing runs on a server, and no audio leaves the Mac.

velvet-align is open source under the [MIT license](LICENSE). It is made by Love Wins Media, Inc. for AudienceKit, and its output format (`velvet-syllables/1`, below) is plain JSON that other players can read too.

The full docs are at https://lwm-luminx.github.io/velvet-align/.

## Your audio, your lyrics license

velvet-align is a timing tool, not a source of music or lyrics, and it does not license either one.

- **Audio.** Run it only on recordings you own or are licensed to use. It reads a local file; it never streams, downloads or records music, and it doesn't time a streaming service's playback.
- **Lyrics.** Showing a song's words on a screen in public needs a lyrics (and often a karaoke or sync) license from the publisher or a licensed provider, whatever tool did the timing. velvet-align uses words you give it, words from your own Musixmatch key under your Musixmatch terms, or words AudienceKit provides under its licenses. It never scrapes lyrics, and its timing files keep no words.
- **Your responsibility.** Whether a venue may play a recording and show its words in public is between the venue, its performing-rights and lyric licenses, and the rights holders. This repository holds no lyrics or audio, and its tests use made-up lines.

1. **Vocal stem.** Demucs (`htdemucs`) separates the vocals so the backing track doesn't disturb the alignment.
2. **Forced alignment.** A wav2vec2 character model (`facebook/wav2vec2-large-robust-ft-libri-960h`) gives letter probabilities every 20 ms. The licensed lyrics are aligned to them with CTC (`src/ctc.rs`). Each usable LRC, TTML or caller-supplied timestamp opens a window through the lines before the next timestamp. Untimed lyrics before the first timestamp align together.
3. **Syllables.** Words are split by English spelling rules, the same rules as StaffKit's `Syllabifier`. Given CMUdict's dictionary file (`--cmudict`, or `VELVET_ALIGN_CMUDICT`), its syllable counts are used too. Each syllable starts at its first letter and ends where the next one starts, so held vowels keep their length.
4. **Confidence.** Each syllable gets the mean probability of its letters. A mean below 0.35 flags a possible `mismatch` between the words and the recording. A line that starts more than 1.5 s from its line timing is flagged `drift`.
5. **Automatic retry.** When a vocal pass flags any lines, the aligner runs the character model on the corresponding sections of the original mix, with 1.5 seconds of context on each side. Overlapping sections are combined. It keeps clean lines fixed and accepts only unflagged replacements that fit their neighbors and pass the anchor check. Unresolved lines stay flagged. Decoding and transcript alignment still cover the recording. Acoustic inference reuses the vocal pass outside the selected regions. Explicit `--no-separate` and manual Bad Timing retries use just their chosen source.

velvet-align is written in Rust: one program and one library, with no Python. The models run in [ONNX Runtime](https://onnxruntime.ai), on the CPU, and the audio is decoded in Rust ([Symphonia](https://github.com/pdeljanov/Symphonia): MP3, AAC and ALAC in M4A, FLAC, WAV, AIFF, Ogg Vorbis, CAF). The same code runs as a command, as a background agent for Velvet Display, and inside an app through its C library. The Python tool it replaces is kept in [`archive/python`](https://github.com/lwm-luminx/velvet-align/tree/main/archive/python) in the repository ; the model conversion lives in [`models/`](models/README.md). Neither is part of the crates.io package.

## Install

```sh
brew install chromaprint                   # optional fpcalc for recording fingerprints
cargo install velvet-align                 # from crates.io; or --git https://github.com/lwm-luminx/velvet-align
```

As a Rust library: `cargo add velvet-align` (add `default-features = false` to leave out the models and audio decoding).

The models (1.6 GB) are downloaded from Hugging Face into `~/Library/Application Support/velvet-align/models` the first time a song is timed (or into `--models`, or `VELVET_ALIGN_MODELS_DIR`).

### Models

The models folder holds four files: `wav2vec2.onnx` and `wav2vec2.json`, and `htdemucs.onnx` and `htdemucs.json`. velvet-align downloads the two ONNX files, checks each against the SHA-256 pinned in `src/download.rs`, and writes the JSON beside it. Both are ONNX conversions of Meta's original weights, made by others and checked against the PyTorch originals before they were pinned:

| File | Model | Converted by | Checked against PyTorch |
| --- | --- | --- | --- |
| `wav2vec2.onnx` (1.26 GB) | [`facebook/wav2vec2-large-robust-ft-libri-960h`](https://huggingface.co/facebook/wav2vec2-large-robust-ft-libri-960h) | [`darjusul/wav2vec2-ONNX-collection`](https://huggingface.co/darjusul/wav2vec2-ONNX-collection) | the same letter in every frame; logits within 5.7e-3 |
| `htdemucs.onnx` (316 MB) | `htdemucs` ([facebookresearch/demucs](https://github.com/facebookresearch/demucs)) | [`StemSplitio/htdemucs-onnx`](https://huggingface.co/StemSplitio/htdemucs-onnx) | within 1.2e-4 of `model(mix)` |

The wav2vec2 model is the "robust" one: pretrained on noisy and varied speech (Libri-Light, Common Voice, Switchboard, Fisher) as well as audiobooks, then fine-tuned on LibriSpeech. On an 1894 cylinder recording it was about 11 times as confident as `wav2vec2-large-960h-lv60-self`, the model velvet-align used before, and as good on clean speech.

An app can download the two ONNX files itself (Velvet Display and Arbiter do, to show progress): an ONNX file without its JSON whose SHA-256 is the pinned one is taken as it is, and velvet-align writes its JSON. A folder that holds the earlier exports of `wav2vec2-large-960h-lv60-self` and `htdemucs` is brought up to date. A folder whose JSON names another model is left alone, and `VELVET_ALIGN_NO_DOWNLOAD=1` uses the folder as it is, never downloading. `models/export_onnx.py` still exports the original PyTorch models (the JSON can rename the graph's input and output, and `htdemucs.json` without `"graph": "waveform"` means the network between Demucs's spectrogram and its inverse, which are then done in Rust):

```sh
python3 -m venv /tmp/export && /tmp/export/bin/pip install torch torchaudio "transformers<5" demucs onnx onnxruntime huggingface_hub
/tmp/export/bin/python models/export_onnx.py /path/to/models
```

### ONNX Runtime

The default build statically links ONNX Runtime using the `ort` crate's downloaded native binaries. The macOS arm64 release needs no separate Homebrew ONNX Runtime installation or Python interpreter. Audio model weights are separate files. The models run on the CPU by default. `--device coreml` is available for the alignment model; Demucs and the research embedding backends use the CPU.

### Build options

`cargo build --release` builds `velvet-align` and the library (`libvelvet_align.a` and `libvelvet_align.dylib`). Features: `models` (on by default: ONNX Runtime and audio decoding; without it the tool can identify, find words and `--dry-run`, but not time) and `mirror` (a local MusicBrainz mirror over PostgreSQL, `--musicbrainz-dsn`).

## Run

Velvet Display's setup (Sing-along lyrics › Syllable captions) shows the command with the song and folders filled in:

```sh
velvet-align --audio "Defying Gravity.m4a" --title "Defying Gravity" --artist "Idina Menzel" \
  --spotify-track 4uLU6hMCjMI75M1A2tKUQC --lyrics-folder ".../Velvet Display/Lyrics" --out ".../Velvet Display/Timing"
```

- **Words.** Taken from `--lyrics FILE` (LRC, TTML or text), else the venue's file in the Lyrics folder, else Musixmatch with `MUSIXMATCH_API_KEY`, else AudienceKit's (below). Musixmatch's words are used for the alignment and never written down by velvet-align. Lyrics are never scraped.
- **Words through AudienceKit.** A Mac with no Musixmatch key gets the words through AudienceKit, which fetches them with its own key and keeps them. velvet-align signs in nowhere, so it leaves a request in `~/Library/Application Support/Velvet Display/Lyrics Requests` and Velvet Display (signed in with the music permission) answers it into `Lyrics Cache` (`<key>.lrc`, `<key>.txt`, or `<key>.none` when AudienceKit has none). A folder sweep waits for the answers at its end and times the songs whose words came; a single `--audio` run exits 3 and finds them next time. `--no-audiencekit` turns this off.
- **Identity.** Read from the file's tags (ISRC, MusicBrainz recording ID, barcode), plus the Chromaprint fingerprint. With the `mirror` feature, pass `--musicbrainz-dsn` to look up the recording's works in a local MusicBrainz mirror. The AcoustID web service is free only for non-commercial use, so it isn't called.
- **Works.** Medleys and covers can be given with `--work "title=Bring Him Home,kind=medley,start=0,end=105"`. Repeat it for each work. A mashup (overlapping works) is shown with attribution only.

## Fingerprint a file

velvet-align has Chromaprint's fingerprint built in (a Rust port of its MIT-licensed parts, see
[ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)), so any project can fingerprint audio without `fpcalc`: from the command
line, from Rust (`velvet_align::chromaprint`), or from C, Swift or anything with a C FFI (`velvet_align_fingerprint`).

```sh
velvet-align --fingerprint Song.flac              # {"fingerprint": [...], "compressed": "AQAA...", "duration": 215.3}
velvet-align --fingerprint Song.flac --length 0   # the whole file, for a timeline
```

```rust
let mut printer = velvet_align::chromaprint::Chromaprint::new();
printer.consume(&samples_11025_hz_mono_i16);
let compressed = printer.compressed(); // what fpcalc prints and AcoustID takes
```

The raw values match `fpcalc -raw` bit for bit on the same 11025 Hz samples; from a file, velvet-align resamples with
its own resampler (Chromaprint's is LGPL and isn't ported), so a few bits can differ, as between two encodings of one
recording. Compare with `velvet_align::identity::similarity`.

## A night's set

`--folder` times every audio file in a folder and its subfolders, one after another, loading the models once. Songs already timed with the same words and model are skipped, so the Mac can run it again as files arrive.

```sh
velvet-align --folder ~/Music/Tonight --dry-run                       # what would be timed
velvet-align --folder ~/Music/Tonight
velvet-align --folder ~/Music/Tonight --playlist "Sunday Set.csv" --missing "to buy.csv"
```

- **Songs.** Each file's title, artist and ISRC come from its tags, else its name (`Artist - Title`, a leading track number dropped). A Spotify track ID anywhere in the name is used too.
- **Playlist.** `--playlist` times only that playlist's tracks, in its order, with Spotify's names and track IDs, so Velvet Display finds the timing for the song Spotify is playing and shares it with other venues. It reads an Exportify CSV (`Track URI`, `Track Name`, `Artist Name(s)`, `ISRC`), a JSON track list (`spotifyTrackId`, `title`, `artist`, `isrc`, as in AudienceKit's media playlists), or text with one Spotify link a line. Each track takes the file with its Spotify ID in the name, else its ISRC, else its artist and title, else its title. `--missing` writes the tracks with no file to a CSV, a list of what to buy.
- **Result.** One line per song timed, then a summary: timed, already timed, no lyrics, no audio, failed. A song that fails doesn't stop the rest; the exit code is 1 when any failed.

## Audio features and model research

The combined Rust pipeline runs feature extraction, lyric alignment, and melody extraction:

```sh
velvet-align --folder "$HOME/Music/Velvet Lossless" --all --sound-models all --models /path/to/research/models
```

Use `--features-only` to extract audio features without looking up lyrics. Use `--no-embeddings` for DSP alone, and `--no-separate` to measure the mix without downloading/running Demucs. Features include estimated tempo/beat grid, onsets, EBU R128 loudness, spectral statistics, and pitch/key estimates. The beat grid is a DSP estimate, not a trained downbeat detector.

`--sound-models clap2,beats,musicfm,clap` selects independent, versioned ONNX embeddings. `all` selects all four. BEATs is the **provisional default**, based on a small local research comparison; see [research results and setup](docs/AUDIO_RESEARCH.md). BEATs and MusicFM require the locally exported artifacts; CLAP and CLAP2 have pinned downloads. The runtime and audio preprocessing are Rust; the optional developer export script uses Python once to produce ONNX files.

Results are saved under the output directory's `Features/` folder. Unchanged successful features are cached independently of lyric timing. Partial model successes survive failures and retries. `--force` recomputes them. This pipeline produces audio features and embeddings; it does not implement lyric-topic embeddings, prose summaries, or AudienceKit worker reporting.

## A whole music library

`--folder` works on a whole library too, not only a night's set, so songs are timed before anyone plays them:

```sh
velvet-align --folder ~/Music/Music/Media.localized --dry-run    # what would be timed
velvet-align --folder ~/Music/Music/Media.localized             # run it again whenever songs are added
```

- **MusicBrainz.** Each file is identified on MusicBrainz, in the same order as Velvet Display's Song window: its MusicBrainz tag, else its ISRC (the recording closest in length), else a search by artist and title (score 90 or more, length within 10 seconds). The recording's MBID, its works and how it performs them (cover, medley, live) go into the timing file. Velvet Display then shares the timing of a song with no Spotify track by its MBID, and any venue with the same recording finds it.
- **Rate limit.** MusicBrainz is asked at most once a second, with a User-Agent that names the tool and audiencekit.com and no person. `--musicbrainz-server` points at a local mirror, which has no limit, and `--no-musicbrainz` turns this off.
- **What it remembers.** The sweep keeps `.velvet-align/library.json` in the Timing folder, with each file's path, size and modification time. Before reusing a timing, the sweep checks for revised local lyrics and changes to previously used AudienceKit cache entries. It does not poll remote providers for changes. Use `--force` to refresh those. MusicBrainz is asked about each file once. A file with no lyrics is tried again after a week. A replaced file starts over.
- **Older timings.** A song timed before MusicBrainz knew it isn't timed again: its file takes the MBID and the name that goes with it.
- **Sharing.** Velvet Display shares new timing files within a minute while it runs, signed in with the music permission. Songs with a Spotify track are shared by the track, and the rest by their MBID.

## From Velvet Display

Velvet Display is sandboxed, so it can't start the aligner itself. Run the aligner once in the background instead:

```sh
velvet-align --install-agent      # a launchd agent: runs now and at every login
velvet-align --uninstall-agent    # stops and removes it
```

Then **Time These Songs** (setup, Music folder) or **Display › Time a Folder of Songs…** hands it a folder:
- Velvet Display writes a job to `Velvet Display/Timing Jobs`.
- The agent times the folder's songs and keeps `<job>.status.json` up to date. Velvet Display shows progress from it.
- Whenever a song is marked as badly timed, the agent goes through the folders it has already timed again, so that song is timed the other way.
- Log: `~/Library/Logs/velvet-align.log`.

`--install-agent` remembers `--out`, `--models`, `--cmudict`, `--lyrics-folder`, `--no-separate` and `--no-musicbrainz` for the agent.

## In an app (Velvet Display, Arbiter)

The library has a small C interface (`include/velvet_align.h`), so an app can time songs itself, with no Python and no separate program. Requests and answers are JSON:

```c
char *answer = velvet_align_time_song("{\"audio\": \"/path/song.m4a\", \"lyricsFile\": \"/path/song.lrc\", "
                                      "\"out\": \"/path/Timing\", \"models\": \"/path/models\"}");
/* {"outcome": "timed", "file": ".../<key>.json", "message": "...", "document": {...the timing file...}} */
velvet_align_free_string(answer);
```

- `velvet_align_time_song`: one song. The words can be a file (`lyricsFile`) or the lines themselves (`lines`, with `times` for line timing), so an app can hand over words it already has. The answer carries the timing document.
- `velvet_align_time_folder`: a folder or a playlist, with a progress callback as each song starts and ends.
- `velvet_align_fingerprint`: a file's Chromaprint fingerprint (`{"audio": path, "seconds"?: 120}` to the raw sub-fingerprints, the compressed form `fpcalc` prints, and the duration), computed in process, for a sandboxed app that can't run `fpcalc`. It doesn't wait for timing running on another thread.
- The models are loaded on the first song and kept for the next. Every string returned is freed with `velvet_align_free_string`.

Link `libvelvet_align.a` (with the system libraries `cargo rustc --release --lib --crate-type staticlib -- --print native-static-libs` lists), and ship `libonnxruntime.dylib` in the app's `Frameworks`. A sandboxed app needs read access to the audio and models and write access to the Timing folder; it reaches MusicBrainz only with the network client entitlement (or pass `noMusicbrainz`).

## Output

The tool writes one Velvet JSON file (`velvet-syllables/1`) per recording to the Timing folder. The file is named for its cache key: the recording's MusicBrainz ID, ISRC or fingerprint (never a file hash), plus the lyric version and the model version. Changing the lyric version or model makes a new file. Correcting timestamps alone replaces the timing under the same filename. The optional `alignmentInput` field is a digest of the input lines, timestamps and ownership flag.

Each timing, feature, library index and companion TTML file is staged beside its destination, synced and atomically renamed. The TTML is published first so a failed TTML write cannot create a new JSON cache hit. Each file has its own commit point.

The compact JSON uses the same fields as earlier version 1 files. Each line has at most 120 display points. Simultaneous starts share a point. Denser lines combine adjacent syllables, summing their Unicode scalar lengths and keeping the first start, last end and lowest confidence in each group. Each pitch or bass frame still refers to its original sample time. Read beyond the last frame as silence.

### Reviewing timing quality

Run `velvet-align --quality "/path/to/Timing"` for a JSON list of files sorted by increasing score. It reads existing version 1 files, including files written before 0.8.0, without changing them or loading models. It reads the top level of the directory and excludes the Rejected subfolder. Each report row identifies the file, title and artist.

New timing files and report rows carry the same review fields.

- `qualityScore` averages the review credit for each sung line after retry. In `qualityVersion` 2, flagged lines get zero. Unflagged lines with mean syllable confidence below 0.40 get 76 points and stronger lines get 86. These bands reflect observed agreement within half a second on a small whole-mix sample. Files without confidence values retain the earlier flags-only calculation for those lines. `poorQuality` is true below 80. Both fields are null for instrumentals. The score helps prioritize listening and does not guarantee correct timing.
- `sungLines`, `flaggedLines`, `mismatchLines` and `driftLines` give the counts behind the score. Instrumental lines have no syllables and do not count.
- `qualityTimeline` groups lines by their start time in ten-second windows, including the start and excluding the end. Windows without a line onset are omitted. A sustained line counts once. Each window carries its `score` and number of `lines`. A window with flags adds mismatch and drift counts and the zero-based `flagged` indexes into the original `lines` array. Use those lines' exact times for seeking.

For example, this window has one mismatch and three strong lines. The display can jump to `lines[17].start`.

```json
{"start":40,"end":50,"score":64.5,"lines":4,"flagged":[17],"mismatch":1,"drift":0}
```


The file keeps times and line digests, never the words. Velvet Display joins the words back in at show time. When the words are the venue's own (from its LRC or TTML files), a TTML copy is also written beside the JSON for other players to use.

## Third-party licenses

Every project velvet-align ports code from, every model it runs and the data it reads are credited in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md); the notices of the code it ports are in [LICENSE](LICENSE).

velvet-align's own code is MIT. It bundles no models, audio or lyrics. Its Rust dependencies are all permissive (MIT, Apache-2.0, BSD, ISC, Zlib, Unicode-3.0, CDLA-Permissive-2.0 for webpki-roots' certificate list) except these:

| Component | Used for | License |
| --- | --- | --- |
| Symphonia | decoding audio | MPL-2.0 (file-level copyleft: changes to its own files stay MPL; linking is fine) |
| ONNX Runtime (loaded at run time, not linked) | running the models | MIT |
| Demucs `htdemucs` weights (downloaded, not bundled) | the vocal stem | Not clear. Demucs's code is MIT, but its README says the weights were trained on MUSDB HQ, which holds research-only tracks, and 800 more songs. See [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md). `--no-separate` runs without them |
| `facebook/wav2vec2-large-robust-ft-libri-960h` weights (downloaded, not bundled) | letter probabilities | Apache-2.0 |
| Chromaprint `fpcalc` (Homebrew, run as a separate program) | the recording's fingerprint | LGPL-2.1 |
| Chromaprint's MIT-licensed parts (chroma, filters, classifiers, compressor), ported to Rust in `src/chromaprint.rs` | the in-process fingerprint (`velvet_align_fingerprint`) | MIT, Copyright (C) 2010-2016 Lukas Lalinsky (notice in `LICENSE`); its LGPL resampler is not ported |
| CMUdict dictionary file (optional, `--cmudict`) | syllable counts | BSD-2-Clause |
| PyTorch, transformers, Demucs (only to export the models, `models/`) | making the ONNX files | BSD-style, Apache-2.0, MIT |

The Python tool's GPL extras (mutagen for tags, the cmudict package) are gone: tags are read with lofty (MIT/Apache-2.0), and CMUdict is read from its dictionary file. `cargo license` lists every dependency. The AcoustID web service is free only for non-commercial use, so velvet-align never calls it. MusicBrainz data is CC0 (core data).

## More open source from Love Wins Media

- **[diverse_shuffle](https://github.com/lwm-luminx/diverse_shuffle)** ([docs](https://lwm-luminx.github.io/diverse_shuffle/)): a seeded, rule-based diverse shuffle for playlists and lists, in Rust with a pure-Ruby twin.
- **[retcon](https://github.com/lwm-luminx/retcon)** ([docs](https://lwm-luminx.github.io/retcon/)): VCS-style field-level history, proposals and targeted reverts for Active Record on PostgreSQL.
- **[graph_query](https://github.com/lwm-luminx/graph_query)** ([docs](https://lwm-luminx.github.io/graph_query/)): graph traversals and Cypher queries for Active Record on PostgreSQL, on recursive CTEs.
- **[Garage RAG](https://github.com/lwm-luminx/garage-rag)** ([garagerag.app](https://garagerag.app/)): local-first personal RAG with an MCP server.

Every project and its docs: <https://lwm-luminx.github.io/>. Built alongside [AudienceKit](https://audiencekit.com/open-source/).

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
