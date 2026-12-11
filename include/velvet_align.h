/* velvet-align's C library: syllable timing for sung lyrics, for Velvet Display and Arbiter. Requests and answers
 * are JSON; free every returned string with velvet_align_free_string. MIT licensed. */

#ifndef VELVET_ALIGN_H
#define VELVET_ALIGN_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Called as each song starts (outcome NULL) and ends; the strings live only for the call. */
typedef void (*velvet_align_progress)(void *context, size_t number, size_t total, const char *song,
                                      const char *outcome);

/* One song. Request: {"audio": path, "title"?, "artist"?, "album"?, "isrc"?, "mbid"?, "spotifyTrackIds"?: [],
 * "works"?: ["title=...,kind=..."], "lyricsFile"?: path, "lines"?: [], "times"?: [seconds or null],
 * "venueOwned"?: bool, "source"?: string, plus the settings below}.
 * Answer: {"outcome": "timed" | "already timed" | "no lyrics" | "words asked for" | "failed", "file"?, "message"?,
 * "document"? (the Velvet timing JSON), "error"?}. */
char *velvet_align_time_song(const char *request_json);

/* A folder of audio files, or a playlist's tracks found there. Request: {"folder": path, "playlist"?: path,
 * "missing"?: csv path, "dryRun"?: bool, plus the settings below}. Answer: {"code": 0 | 1 (some failed) | 2 |
 * 3 (stopped by velvet_align_stop), "error"?}.
 *
 * Settings: "out" (the Timing folder), "models" (the models folder), "device" ("auto" | "cpu" | "coreml"; auto runs
 * on the CPU), "separate" (default true), "force", "lyricsFolder", "musixmatchKey", "noAudiencekit",
 * "noMusicbrainz", "musicbrainzServer", "cmudict" (a CMUdict file). */
char *velvet_align_time_folder(const char *request_json, velvet_align_progress progress, void *context);

/* A file's Chromaprint fingerprint (Chromaprint's MIT-licensed parts, ported; Copyright (C) 2010-2016 Lukas Lalinsky).
 * Request: {"audio": path, "seconds"?: number (default 120, 0 for the whole file)}. Answer: {"fingerprint": [raw
 * sub-fingerprints, about eight a second], "compressed": what fpcalc prints and AcoustID takes, "duration": the whole
 * file in seconds} or {"error"}. Safe to call while a song or folder is being timed on another thread. */
char *velvet_align_fingerprint(const char *request_json);

/* Asks the velvet_align_time_folder call running on another thread to stop soon (between songs, or between Demucs
 * and wav2vec2 pieces of the song it's on); it then answers {"code": 3}. Velvet Display calls it when it starts
 * playing music. A stop with no call running is dropped when the next call starts. */
void velvet_align_stop(void);

/* The library's version; static, not freed. */
const char *velvet_align_version(void);

void velvet_align_free_string(char *string);

#ifdef __cplusplus
}
#endif

#endif
