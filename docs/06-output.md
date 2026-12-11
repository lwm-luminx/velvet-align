# Output

## Output

The tool writes one Velvet JSON file (`velvet-syllables/1`) per recording to the Timing folder. The file is named for its cache key: the recording's MusicBrainz ID, ISRC or fingerprint (never a file hash), plus the lyric version and the model version. Changing the lyrics or the model makes a new file.

The file keeps times and line digests, never the words. Velvet Display joins the words back in at show time. When the words are the venue's own (from its LRC or TTML files), a TTML copy is also written beside the JSON for other players to use.
