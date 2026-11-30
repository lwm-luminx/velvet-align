# velvet-align

Times a song's lyrics syllable by syllable for [Velvet Display](https://audiencekit.com)'s sing-along captions. It runs on the venue's own Mac, using an audio file of the song that the venue owns. Nothing runs on a server, and no audio leaves the Mac.

velvet-align is open source under the [MIT license](LICENSE). It is made by Love Wins Media, Inc. for AudienceKit, and its output format (`velvet-syllables/1`, below) is plain JSON that other players can read too.

## Your audio, your lyrics license

velvet-align is a timing tool, not a source of music or lyrics, and it does not license either one.

- **Audio.** Run it only on recordings you own or are licensed to use. It reads a local file; it never streams, downloads or records music, and it doesn't time a streaming service's playback.
- **Lyrics.** Showing a song's words on a screen in public needs a lyrics (and often a karaoke or sync) license from the publisher or a licensed provider, whatever tool did the timing. velvet-align uses words you give it, words from your own Musixmatch key under your Musixmatch terms, or words AudienceKit provides under its licenses. It never scrapes lyrics, and its timing files keep no words.
- **Your responsibility.** Whether a venue may play a recording and show its words in public is between the venue, its performing-rights and lyric licenses, and the rights holders. This repository holds no lyrics or audio, and its tests use made-up lines.

1. **Vocal stem.** Demucs (`htdemucs`) separates the vocals so the backing track doesn't disturb the alignment.
2. **Forced alignment.** A wav2vec2 character model (`facebook/wav2vec2-large-960h-lv60-self`) gives letter probabilities every 20 ms. The licensed lyrics are aligned to them with CTC (`velvet_align/ctc.py`). With line timing (an LRC file), each line is aligned inside its own window and checked against it.
3. **Syllables.** Words are split by English spelling rules, the same rules as StaffKit's `Syllabifier`. When `cmudict` is installed, CMUdict's syllable counts are used too. Each syllable starts at its first letter and ends where the next one starts, so held vowels keep their length.
4. **Confidence.** Each syllable gets the mean probability of its letters. A line below 0.35 is flagged `mismatch`: the audio sings something other than these words there. A line that starts more than 1.5 s from its line timing is flagged `drift`.

PyTorch runs the models on Apple Silicon's GPU (Metal, `mps`).

## Install

```sh
brew install chromaprint            # fpcalc, for the recording's fingerprint
pipx install --python 3.12 "velvet-align[all] @ git+https://github.com/lwm-luminx/velvet-align"
```

The tool needs Python 3.10 to 3.14, because Demucs's dependencies don't build on 3.15 yet. The first run downloads the models (about 1.5 GB).

The extras are optional: `align` (the models), `tags` (mutagen), `cmudict`, `musicbrainz` (a local mirror over PostgreSQL), and `all`.

## Run

Velvet Display's setup (Sing-along lyrics › Syllable captions) shows the command with the song and folders filled in:

```sh
velvet-align --audio "Defying Gravity.m4a" --title "Defying Gravity" --artist "Idina Menzel" \
  --spotify-track 4uLU6hMCjMI75M1A2tKUQC --lyrics-folder ".../Velvet Display/Lyrics" --out ".../Velvet Display/Timing"
```

- **Words.** Taken from `--lyrics FILE` (LRC, TTML or text), else the venue's file in the Lyrics folder, else Musixmatch with `MUSIXMATCH_API_KEY`, else AudienceKit's (below). Musixmatch's words are used for the alignment and never written down by velvet-align. Lyrics are never scraped.
- **Words through AudienceKit.** A Mac with no Musixmatch key gets the words through AudienceKit, which fetches them with its own key and keeps them. velvet-align signs in nowhere, so it leaves a request in `~/Library/Application Support/Velvet Display/Lyrics Requests` and Velvet Display (signed in with the music permission) answers it into `Lyrics Cache` (`<key>.lrc`, `<key>.txt`, or `<key>.none` when AudienceKit has none). A folder sweep waits for the answers at its end and times the songs whose words came; a single `--audio` run exits 3 and finds them next time. `--no-audiencekit` turns this off.
- **Identity.** Read from the file's tags (ISRC, MusicBrainz recording ID, barcode; needs `mutagen`), plus the Chromaprint fingerprint. Pass `--musicbrainz-dsn` to look up the recording's works in a local MusicBrainz mirror. The AcoustID web service is free only for non-commercial use, so it isn't called.
- **Works.** Medleys and covers can be given with `--work "title=Bring Him Home,kind=medley,start=0,end=105"`. Repeat it for each work. A mashup (overlapping works) is shown with attribution only.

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
- **What it remembers.** The sweep keeps `.velvet-align/library.json` in the Timing folder, with each file's path, size and modification time. A file that was timed, and whose timing file is still there, is skipped without fetching its words again. MusicBrainz is asked about each file once. A file with no lyrics is tried again after a week. A replaced file starts over.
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

## Output

The tool writes one Velvet JSON file (`velvet-syllables/1`) per recording to the Timing folder. The file is named for its cache key: the recording's MusicBrainz ID, ISRC or fingerprint (never a file hash), plus the lyric version and the model version. Changing the lyrics or the model makes a new file.

The file keeps times and line digests, never the words. Velvet Display joins the words back in at show time. When the words are the venue's own (from its LRC or TTML files), a TTML copy is also written beside the JSON for other players to use.

## Third-party licenses

velvet-align's own code is MIT. It bundles no models, audio or lyrics; it installs these from PyPI and downloads the models on first run:

| Component | Used for | License |
| --- | --- | --- |
| numpy | everything | BSD-3-Clause |
| PyTorch, torchaudio, torchcodec | running the models | BSD-style |
| Hugging Face transformers | loading wav2vec2 | Apache-2.0 |
| Demucs and its `htdemucs` weights | the vocal stem | MIT |
| `facebook/wav2vec2-large-960h-lv60-self` weights | letter probabilities | Apache-2.0 |
| soundfile | reading audio | BSD-3-Clause |
| Chromaprint `fpcalc` (Homebrew, run as a separate program) | the recording's fingerprint | LGPL-2.1 |
| mutagen (`tags` extra) | reading the file's tags | GPL-2.0-or-later |
| cmudict (`cmudict` extra) | syllable counts | GPL-3.0-or-later (package); BSD-2-Clause (dictionary) |
| psycopg (`musicbrainz` extra) | a local MusicBrainz mirror | LGPL-3.0 |

The `tags` and `cmudict` extras are GPL. They are optional and installed only when you ask for them; velvet-align works without them (names come from file names, and syllables from spelling rules). If you redistribute velvet-align together with them, follow their licenses for that bundle. The AcoustID web service is free only for non-commercial use, so velvet-align never calls it. MusicBrainz data is CC0 (core data).

## Contributing

Issues and pull requests are welcome. Please keep copyrighted lyrics and audio out of issues, tests and fixtures: use made-up lines, or add a public domain song to `tests/public_domain/songs.json` by its source.

## Test

```sh
pip install -e ".[test]" && pytest -q
```

The tests use made-up lines, plus real public domain songs that are never committed: `tests/public_domain/songs.json` lists each song's source (words from Wikisource, recordings from Wikimedia Commons, US public domain) and its sha256, and `fetch.py` downloads them into `tests/public_domain/.cache/`. Without them those tests are skipped.

```sh
python tests/public_domain/fetch.py                       # words and recordings, checked against songs.json
pytest -q                                                 # the model-free tests, public domain songs included
VELVET_ALIGN_MODELS=1 pytest -q -s tests/test_public_domain_models.py   # end to end with the models (slow)
```

The end-to-end run times each public domain recording against the vocal stem and the whole mix, and checks that the lines come in order, at least 80% of them unflagged. A song with `reference.line_starts` in songs.json (measured by ear) is also checked to within half a second. To add a song, add its Wikisource page and Commons file to songs.json, then `fetch.py --pin` and review the diff.
