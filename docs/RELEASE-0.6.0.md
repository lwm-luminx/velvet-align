# velvet-align 0.6.0

- Cleaner vocal pitch contour: no notes in instrumental breaks (relative vocal floor and lyric line gate) and no blips shorter than 150 ms (periodicity hysteresis, gap bridging, 5-frame median, minimum run). See `docs/AUDIO_RESEARCH.md`, "Cleaned vocal contour".
- Per-syllable melody notes come from the same cleaned contour Velvet draws, and need at least 2 voiced frames.
- `examples/pitch_stats.rs` measures and compares melody cleanliness of timing files.
- Version bumps (`yin-research/4`, `key-c-yin-original/3`, voice `yin/2`) re-time cached songs on the next scan.
- The JSON format is unchanged (`velvet-syllables/1`): Velvet Display and Arbiter read 0.6 files as before.
