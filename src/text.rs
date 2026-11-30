//! Lyric text the way Velvet Display reads it: line digests (in step with StaffKit's `LyricTimingDigest` and the
//! API's `LyricTiming.line_hash`), syllables (StaffKit's `Syllabifier`, with CMUdict's counts when a dictionary is
//! given), and the NFC scalar counting the timing file's syllable lengths use.

use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

use sha2::{Digest, Sha256};
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

fn is_word_category(c: char) -> bool {
    use GeneralCategory::*;
    matches!(
        get_general_category(c),
        UppercaseLetter
            | LowercaseLetter
            | TitlecaseLetter
            | ModifierLetter
            | OtherLetter
            | DecimalNumber
            | LetterNumber
            | OtherNumber
    )
}

fn is_alpha(c: char) -> bool {
    use GeneralCategory::*;
    matches!(
        get_general_category(c),
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
}

fn is_numeric(c: char) -> bool {
    use GeneralCategory::*;
    matches!(get_general_category(c), DecimalNumber | LetterNumber | OtherNumber)
}

/// Compatibility decomposition, accents dropped, lower case, apostrophes removed, every other run of anything but
/// letters and digits one space, trimmed.
pub fn normalized(line: &str) -> String {
    let lower: String = line
        .nfkd()
        .filter(|c| get_general_category(*c) != GeneralCategory::NonspacingMark)
        .collect::<String>()
        .to_lowercase();
    let mut out = String::new();
    let mut gap = false;
    for c in lower.chars() {
        if c == '\'' || c == '\u{2019}' {
            continue;
        }
        if is_word_category(c) {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(c);
        } else {
            gap = true;
        }
    }
    out
}

/// The first `length` hex digits of the text's SHA-256.
pub fn sha(text: &str, length: usize) -> String {
    let hex = hex::encode(Sha256::digest(text.as_bytes()));
    hex[..length.min(hex.len())].to_string()
}

pub fn digest(line: &str) -> String {
    sha(&normalized(line), 16)
}

pub fn lyric_version<S: AsRef<str>>(lines: &[S]) -> String {
    let digests: Vec<String> = lines.iter().map(|l| l.as_ref().trim()).filter(|l| !l.is_empty()).map(digest).collect();
    sha(&digests.join("\n"), 16)
}

/// The line as the timing file counts it: trimmed of spaces, NFC. Lengths and indexes count its chars (scalars).
pub fn scalars(line: &str) -> String {
    line.trim().nfc().collect()
}

// MARK: Syllables

const VOWELS: &str = "aeiouáéíóúàèìòùäëïöüâêîôû";
const DIGRAPHS: [&str; 9] = ["ch", "sh", "th", "ph", "wh", "ck", "ng", "gh", "qu"];

fn is_word_char(c: char) -> bool {
    is_alpha(c) || is_numeric(c)
}

/// One word in syllables by English spelling rules; the same rules as StaffKit's `Syllabifier.split(word:)`.
pub fn split_word(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() <= 3 {
        return if chars.is_empty() { vec![] } else { vec![word.to_string()] };
    }
    // Lower case one char for one, so indexes stay the word's.
    let lower: Vec<char> = chars.iter().map(|c| c.to_lowercase().next().unwrap_or(*c)).collect();
    let n = lower.len() as isize;
    fn vowel(lower: &[char], i: isize) -> bool {
        if i < 0 || i >= lower.len() as isize {
            return false;
        }
        let c = lower[i as usize];
        if VOWELS.contains(c) {
            return true;
        }
        c == 'y' && i > 0 && !vowel(lower, i - 1)
    }
    let mut nuclei: Vec<(isize, isize)> = vec![];
    let mut i = 0;
    while i < n {
        if vowel(&lower, i) {
            let start = i;
            while i < n && vowel(&lower, i) {
                i += 1;
                if lower[(i - 1) as usize] == 'y' && vowel(&lower, i) {
                    break;
                }
            }
            nuclei.push((start, i));
        } else {
            i += 1;
        }
    }
    let at = |k: isize| lower[k as usize];
    if nuclei.len() > 1
        && nuclei.last().unwrap().0 == n - 1
        && at(n - 1) == 'e'
        && !(n >= 3 && at(n - 2) == 'l' && !vowel(&lower, n - 3))
    {
        nuclei.pop();
    }
    if nuclei.len() > 1
        && n >= 3
        && at(n - 1) == 'd'
        && *nuclei.last().unwrap() == (n - 2, n - 1)
        && at(n - 2) == 'e'
        && at(n - 3) != 't'
        && at(n - 3) != 'd'
    {
        nuclei.pop();
    }
    if nuclei.len() <= 1 {
        return vec![word.to_string()];
    }
    let pair = |from: isize| -> String {
        let to = (from + 2).min(n);
        lower[from.max(0) as usize..to as usize].iter().collect()
    };
    let mut cuts: Vec<isize> = vec![];
    for w in nuclei.windows(2) {
        let (_, left_end) = w[0];
        let (right_start, right_end) = w[1];
        let consonants = right_start - left_end;
        if consonants == 0 {
            cuts.push(right_start);
        } else if consonants == 1 {
            cuts.push(left_end);
        } else {
            let last_two = pair(right_start - 2);
            if DIGRAPHS.contains(&last_two.as_str()) || (last_two.ends_with('l') && right_end == n && at(n - 1) == 'e')
            {
                cuts.push(right_start - 2);
            } else {
                let first_two = pair(left_end);
                cuts.push(if DIGRAPHS.contains(&first_two.as_str()) { left_end + 2 } else { left_end + 1 });
            }
        }
    }
    let mut parts = vec![];
    let mut start = 0isize;
    for cut in cuts {
        if start < cut && cut < chars.len() as isize {
            parts.push(chars[start as usize..cut as usize].iter().collect());
            start = cut;
        }
    }
    parts.push(chars[start as usize..].iter().collect());
    parts
}

/// The line in syllables that join back into it exactly, spaces and punctuation riding on each word's last
/// syllable (and anything before the first word on the first). `counts` (a word to syllable count lookup, CMUdict)
/// merges the spelling rules' pieces down to the dictionary's count where it has fewer.
/// A dictionary's syllable count for a word, if it knows the word.
pub type Counts<'a> = &'a dyn Fn(&str) -> Option<usize>;

pub fn split_line(line: &str, counts: Option<Counts>) -> Vec<String> {
    let mut pieces: Vec<String> = vec![];
    let (mut lead, mut word, mut tail) = (String::new(), String::new(), String::new());
    let flush = |pieces: &mut Vec<String>, lead: &mut String, word: &mut String, tail: &mut String| {
        let mut parts = split_word(word);
        if parts.is_empty() {
            return;
        }
        if let Some(counts) = counts {
            parts = fit(parts, counts(word));
        }
        parts[0] = format!("{lead}{}", parts[0]);
        parts.last_mut().unwrap().push_str(tail);
        pieces.extend(parts);
        lead.clear();
        word.clear();
        tail.clear();
    };
    for c in line.chars() {
        if is_word_char(c) || (!word.is_empty() && (c == '\'' || c == '\u{2019}')) {
            if !tail.is_empty() {
                flush(&mut pieces, &mut lead, &mut word, &mut tail);
            }
            word.push(c);
        } else if word.is_empty() {
            lead.push(c);
        } else {
            tail.push(c);
        }
    }
    flush(&mut pieces, &mut lead, &mut word, &mut tail);
    if pieces.is_empty() && !lead.is_empty() {
        pieces = vec![lead];
    }
    pieces
}

/// Merges the shortest neighbouring pieces until there are `count`; more pieces than spelling found are left.
fn fit(mut parts: Vec<String>, count: Option<usize>) -> Vec<String> {
    let Some(count) = count else { return parts };
    while count > 0 && parts.len() > count.max(1) {
        // The first of the shortest pairs, as Python's min() picks.
        let mut index = 0;
        let mut best = usize::MAX;
        for i in 0..parts.len() - 1 {
            let length = parts[i].chars().count() + parts[i + 1].chars().count();
            if length < best {
                best = length;
                index = i;
            }
        }
        let next = parts.remove(index + 1);
        parts[index].push_str(&next);
    }
    parts
}

/// CMUdict: each word's syllable count (vowel phonemes carry a stress digit), from its first pronunciation.
pub struct Cmudict(HashMap<String, usize>);

impl Cmudict {
    /// Reads `cmudict.dict` (`word PH1 PH2 ...`, alternates as `word(2)`, `#` comments).
    pub fn parse(text: &str) -> Cmudict {
        let mut map = HashMap::new();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let mut fields = line.split_whitespace();
            let Some(word) = fields.next() else { continue };
            if word.contains('(') {
                continue;
            }
            let count = fields.filter(|p| p.chars().last().is_some_and(|c| c.is_ascii_digit())).count();
            map.entry(word.to_lowercase()).or_insert(count);
        }
        Cmudict(map)
    }

    pub fn count(&self, word: &str) -> Option<usize> {
        self.0.get(&word.to_lowercase().replace('\u{2019}', "'")).copied()
    }
}

static CMUDICT: OnceLock<Option<Cmudict>> = OnceLock::new();

/// Loads CMUdict once for the process from `path` (or `VELVET_ALIGN_CMUDICT`); without one, spelling rules only.
pub fn load_cmudict(path: Option<&Path>) -> bool {
    CMUDICT
        .get_or_init(|| {
            let path =
                path.map(Path::to_path_buf).or_else(|| std::env::var_os("VELVET_ALIGN_CMUDICT").map(Into::into))?;
            std::fs::read_to_string(path).ok().map(|t| Cmudict::parse(&t))
        })
        .is_some()
}

pub fn cmudict() -> Option<&'static Cmudict> {
    CMUDICT.get().and_then(Option::as_ref)
}

/// The line in syllables, CMUdict's counts where a dictionary is loaded.
pub fn syllables(line: &str) -> Vec<String> {
    match cmudict() {
        Some(dict) => split_line(line, Some(&|w: &str| dict.count(w))),
        None => split_line(line, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digests_match_the_python_tool() {
        // Computed with the Python tool (archive/python), whose digests match StaffKit's and the API's.
        assert_eq!(digest("Don't wait for the bus, Dorothy!"), "2d73093e0af632c3");
        assert_eq!(digest("  Something is sitting on the shelf "), "5b8fd4c4d7e32612");
        assert_eq!(digest("Café — ½ 12"), "ca454435266513e9");
        assert_eq!(digest(""), "e3b0c44298fc1c14");
    }

    #[test]
    fn syllables_join_back_and_match_staffkit() {
        for line in [
            "Defying gravity!",
            "(Oh) I walked a mile in rain gone by",
            "Don't stop us now",
            "♪",
            "",
            "  Little table, purple and blues  ",
            "Supercalifragilisticexpialidocious",
        ] {
            assert_eq!(split_line(line, None).concat(), line);
        }
        assert_eq!(split_line("Defying gravity", None), ["De", "fy", "ing ", "gra", "vi", "ty"]);
        assert_eq!(split_line("little table", None), ["lit", "tle ", "ta", "ble"]);
        assert_eq!(split_line("I loved the time", None), ["I ", "loved ", "the ", "time"]);
        assert_eq!(split_line("(Oh", None), ["(Oh"]);
    }

    #[test]
    fn dictionary_counts_merge_spelling_pieces() {
        let dict = Cmudict::parse("EVERY  EH1 V R IY0\nEVERY(2)  EH1 V ER0 IY0\n");
        assert_eq!(dict.count("Every"), Some(2));
        assert_eq!(split_line("every day", Some(&|w: &str| dict.count(w))), ["eve", "ry ", "day"]);
    }
}
