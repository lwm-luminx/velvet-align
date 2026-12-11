# Overview

Times a song's lyrics syllable by syllable for [Velvet Display](https://audiencekit.com)'s sing-along captions. It runs on the venue's own Mac, using an audio file of the song that the venue owns. Nothing runs on a server, and no audio leaves the Mac.

velvet-align is open source under the [MIT license](https://github.com/lwm-luminx/velvet-align/blob/main/LICENSE). It is made by Love Wins Media, Inc. for AudienceKit, and its output format (`velvet-syllables/1`, below) is plain JSON that other players can read too.

## Your audio, your lyrics license

velvet-align is a timing tool, not a source of music or lyrics, and it does not license either one.

- **Audio.** Run it only on recordings you own or are licensed to use. It reads a local file; it never streams, downloads or records music, and it doesn't time a streaming service's playback.
- **Lyrics.** Showing a song's words on a screen in public needs a lyrics (and often a karaoke or sync) license from the publisher or a licensed provider, whatever tool did the timing. velvet-align uses words you give it, words from your own Musixmatch key under your Musixmatch terms, or words AudienceKit provides under its licenses. It never scrapes lyrics, and its timing files keep no words.
- **Your responsibility.** Whether a venue may play a recording and show its words in public is between the venue, its performing-rights and lyric licenses, and the rights holders. This repository holds no lyrics or audio, and its tests use made-up lines.

1. **Vocal stem.** Demucs (`htdemucs`) separates the vocals so the backing track doesn't disturb the alignment.
2. **Forced alignment.** A wav2vec2 character model (`facebook/wav2vec2-large-robust-ft-libri-960h`) gives letter probabilities every 20 ms. The licensed lyrics are aligned to them with CTC (`src/ctc.rs`). With line timing (an LRC file), each line is aligned inside its own window and checked against it.
3. **Syllables.** Words are split by English spelling rules, the same rules as StaffKit's `Syllabifier`. Given CMUdict's dictionary file (`--cmudict`, or `VELVET_ALIGN_CMUDICT`), its syllable counts are used too. Each syllable starts at its first letter and ends where the next one starts, so held vowels keep their length.
4. **Confidence.** Each syllable gets the mean probability of its letters. A line below 0.35 is flagged `mismatch`: the audio sings something other than these words there. A line that starts more than 1.5 s from its line timing is flagged `drift`.

velvet-align is written in Rust: one program and one library, with no Python. The models run in [ONNX Runtime](https://onnxruntime.ai), on the CPU, and the audio is decoded in Rust ([Symphonia](https://github.com/pdeljanov/Symphonia): MP3, AAC and ALAC in M4A, FLAC, WAV, AIFF, Ogg Vorbis, CAF). The same code runs as a command, as a background agent for Velvet Display, and inside an app through its C library. The Python tool it replaces is kept in [`archive/python`](https://github.com/lwm-luminx/velvet-align/tree/main/archive/python) in the repository ; the model conversion lives in [`models/`](https://github.com/lwm-luminx/velvet-align/blob/main/models/README.md). Neither is part of the crates.io package.
