# velvet-align 0.6.1

- `velvet_align_stop()` (C library): stops a `velvet_align_time_folder` call running on another thread, between songs or part way through one (checked between Demucs segments and wav2vec2 chunks), which then answers `{"code": 3}`. Nothing is written for the song it was on, so the next call times it and the songs after it. Velvet Display calls it when the Mac starts playing music, so timing never competes with playback (Rick 2026-12-07).
- Older apps load 0.6.1 as before; apps built against this header find `velvet_align_stop` optionally, so they still load 0.6.0.
- The version is part of the model name a timing file records, so Velvet Display times its folder again once with 0.6.1 (now pausing whenever music plays).
