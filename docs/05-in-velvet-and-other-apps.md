# In Velvet and other apps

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
