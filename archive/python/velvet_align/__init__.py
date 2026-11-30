"""Syllable timing for Velvet Display's sing-along captions (https://github.com/lwm-luminx/velvet-align).

Aligns licensed lyrics to a song the venue owns, on the venue's Mac: Demucs separates the vocals, a wav2vec2
character model aligns the words to them, CMUdict splits the words into syllables, and the result is a Velvet JSON
timing file (``velvet-syllables/1``) that Velvet Display joins back to the words at show time. The file holds times
and line digests, never the words.
"""

__version__ = "0.1.0"
