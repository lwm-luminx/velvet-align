# Run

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
[ACKNOWLEDGEMENTS.md](https://github.com/lwm-luminx/velvet-align/blob/main/ACKNOWLEDGEMENTS.md)), so any project can fingerprint audio without `fpcalc`: from the command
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
