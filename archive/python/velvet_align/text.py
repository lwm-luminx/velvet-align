"""Lyric text the way Velvet Display reads it: line digests (keep in step with StaffKit's ``LyricTimingDigest`` and the
API's ``LyricTiming.line_hash``), syllables (StaffKit's ``Syllabifier``, with CMUdict's counts when installed), and the
NFC scalar counting the timing file's syllable lengths use."""

from __future__ import annotations

import functools
import hashlib
import unicodedata

_WORD_CATEGORIES = {"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No"}


def normalized(line: str) -> str:
    """Compatibility decomposition, accents dropped, lower case, apostrophes removed, every other run of anything but
    letters and digits one space, trimmed."""
    decomposed = unicodedata.normalize("NFKD", line)
    lower = "".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower()
    out: list[str] = []
    gap = False
    for c in lower:
        if c in ("'", "’"):
            continue
        if unicodedata.category(c) in _WORD_CATEGORIES:
            if gap and out:
                out.append(" ")
            gap = False
            out.append(c)
        else:
            gap = True
    return "".join(out)


def digest(line: str) -> str:
    return hashlib.sha256(normalized(line).encode("utf-8")).hexdigest()[:16]


def sha(text: str, length: int) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def lyric_version(lines: list[str]) -> str:
    digests = [digest(line.strip()) for line in lines if line.strip()]
    return sha("\n".join(digests), 16)


def scalars(line: str) -> str:
    """The line as the timing file counts it: trimmed of spaces, NFC; Python strings index by scalar already."""
    return unicodedata.normalize("NFC", line.strip())


# MARK: Syllables

_VOWELS = set("aeiouáéíóúàèìòùäëïöüâêîôû")
_DIGRAPHS = {"ch", "sh", "th", "ph", "wh", "ck", "ng", "gh", "qu"}


def _is_word_char(c: str) -> bool:
    return c.isalpha() or c.isnumeric()


def split_word(word: str) -> list[str]:
    """One word in syllables by English spelling rules; the same rules as StaffKit's ``Syllabifier.split(word:)``."""
    if len(word) <= 3:
        return [word] if word else []
    lower = word.lower()
    n = len(lower)

    def vowel(i: int) -> bool:
        if i < 0 or i >= n:
            return False
        c = lower[i]
        if c in _VOWELS:
            return True
        return c == "y" and i > 0 and not vowel(i - 1)

    nuclei: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if vowel(i):
            start = i
            while i < n and vowel(i):
                i += 1
                if lower[i - 1] == "y" and vowel(i):
                    break
            nuclei.append((start, i))
        else:
            i += 1
    if (len(nuclei) > 1 and nuclei[-1][0] == n - 1 and lower[-1] == "e"
            and not (n >= 3 and lower[-2] == "l" and not vowel(n - 3))):
        nuclei.pop()
    if (len(nuclei) > 1 and n >= 3 and lower[-1] == "d" and nuclei[-1] == (n - 2, n - 1) and lower[-2] == "e"
            and lower[-3] not in ("t", "d")):
        nuclei.pop()
    if len(nuclei) <= 1:
        return [word]
    cuts: list[int] = []
    for (_, left_end), (right_start, right_end) in zip(nuclei, nuclei[1:]):
        consonants = right_start - left_end
        if consonants == 0:
            cuts.append(right_start)
        elif consonants == 1:
            cuts.append(left_end)
        else:
            last_two = lower[right_start - 2:right_start]
            if last_two in _DIGRAPHS or (last_two[-1] == "l" and right_end == n and lower[-1] == "e"):
                cuts.append(right_start - 2)
            else:
                first_two = lower[left_end:left_end + 2]
                cuts.append(left_end + 2 if first_two in _DIGRAPHS else left_end + 1)
    parts: list[str] = []
    start = 0
    for cut in cuts:
        if start < cut < len(word):
            parts.append(word[start:cut])
            start = cut
    parts.append(word[start:])
    return parts


def split_line(line: str, counts=None) -> list[str]:
    """The line in syllables that join back into it exactly, spaces and punctuation riding on each word's last
    syllable (and anything before the first word on the first). ``counts`` (a word -> syllable count lookup, CMUdict)
    merges the spelling rules' pieces down to the dictionary's count where it has fewer."""
    pieces: list[str] = []
    lead = word = tail = ""

    def flush() -> None:
        nonlocal lead, word, tail
        parts = split_word(word)
        if not parts:
            return
        if counts is not None:
            parts = _fit(parts, counts(word))
        parts[0] = lead + parts[0]
        parts[-1] += tail
        pieces.extend(parts)
        lead = word = tail = ""

    for c in line:
        if _is_word_char(c) or (word and c in ("'", "’")):
            if tail:
                flush()
            word += c
        elif not word:
            lead += c
        else:
            tail += c
    flush()
    if not pieces and lead:
        pieces = [lead]
    return pieces


def _fit(parts: list[str], count: int | None) -> list[str]:
    """Merges the shortest neighbouring pieces until there are ``count``; more pieces than spelling found are left."""
    parts = list(parts)
    while count and len(parts) > max(1, count):
        index = min(range(len(parts) - 1), key=lambda i: len(parts[i]) + len(parts[i + 1]))
        parts[index:index + 2] = [parts[index] + parts[index + 1]]
    return parts


@functools.lru_cache(maxsize=1)
def _cmudict():
    try:
        import cmudict  # type: ignore
    except ImportError:
        return None
    return cmudict.dict()


def cmu_count(word: str) -> int | None:
    """Syllables in the word by CMUdict (vowel phonemes carry a stress digit), or None when it isn't there."""
    entries = _cmudict()
    if entries is None:
        return None
    pronunciations = entries.get(word.lower().replace("’", "'"))
    if not pronunciations:
        return None
    return sum(1 for phoneme in pronunciations[0] if phoneme[-1].isdigit())


def syllables(line: str) -> list[str]:
    """The line in syllables, CMUdict's counts where installed."""
    return split_line(line, counts=cmu_count if _cmudict() is not None else None)
