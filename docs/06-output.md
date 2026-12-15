# Output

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
