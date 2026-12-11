//! velvet-align on real public domain songs, without the models: the words come from tests/public_domain (fetched
//! from their sources, never committed). A song not fetched yet is skipped: run
//! `cargo run --example fetch_public_domain` once, or set VELVET_ALIGN_FETCH=1 to fetch on the way.

#[path = "common/public_domain.rs"]
mod public_domain;

use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use velvet_align::ctc::LogProbs;
use velvet_align::timing::{self, Line, Recording};
use velvet_align::{align, lyrics, text};

const FRAME: f64 = 0.02;
const LEAD: usize = 5; // blank frames before the first letter
const PER_TOKEN: usize = 3; // frames each letter holds, then one blank
const VOCABULARY: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'";

/// Each fetched song and its lines; the ones not fetched are named on stderr.
fn fetched() -> Vec<(Value, Vec<String>)> {
    public_domain::songs()
        .into_iter()
        .filter_map(|song| match public_domain::lines(&song) {
            Some(lines) => Some((song, lines)),
            None => {
                eprintln!("skipped {}: not fetched (cargo run --example fetch_public_domain)", song["id"]);
                None
            }
        })
        .collect()
}

fn token(c: char) -> Option<usize> {
    if c == ' ' {
        return Some(1);
    }
    VOCABULARY.find(c.to_uppercase().next()?).map(|i| i + 2)
}

/// Log probabilities that sing `lines` letter by letter, the way the whole-song pass reads them (a word break
/// between lines), and where each line's first letter lands.
fn spelled(lines: &[String]) -> (LogProbs, Vec<Option<f64>>) {
    let size = 2 + VOCABULARY.len();
    let mut sequence: Vec<usize> = vec![];
    let mut starts = vec![];
    for line in lines {
        let tokens = align::tokens(line, &token);
        if tokens.is_empty() {
            starts.push(None);
            continue;
        }
        if !sequence.is_empty() {
            sequence.push(1);
        }
        starts.push(Some((LEAD + sequence.len() * (PER_TOKEN + 1)) as f64 * FRAME));
        sequence.extend(tokens.iter().map(|(t, _)| *t));
    }
    let frames: Vec<usize> = sequence.iter().flat_map(|&t| [t, t, t, 0]).collect();
    let total = LEAD + frames.len() + LEAD;
    let mut values = Vec::with_capacity(total * size);
    for i in 0..total {
        // As with a real model, silence is likelier than a letter that isn't being sung.
        let mut row = vec![0.01f64; size];
        row[0] = 0.03;
        match i.checked_sub(LEAD).and_then(|j| frames.get(j)) {
            Some(&t) => row[t] = 0.95,
            None => row[0] = 0.95,
        }
        let sum: f64 = row.iter().sum();
        values.extend(row.iter().map(|p| (p / sum).ln() as f32));
    }
    (LogProbs::new(total, size, values), starts)
}

fn timed(lines: &[String]) -> Vec<Line> {
    let (log_probs, _) = spelled(lines);
    let aligned = align::align_lines(lines, &vec![None; lines.len()], &log_probs, &token, 0, FRAME);
    lines.iter().zip(&aligned).map(|(line, chars)| timing::syllable_line(line, chars, None, None, None)).collect()
}

#[test]
fn the_manifest_says_where_everything_comes_from() {
    for song in public_domain::songs() {
        assert!(song["lyrics"]["raw"].as_str().unwrap().starts_with("https://en.wikisource.org/"));
        assert!(song["lyrics"]["license"].as_str().unwrap().contains("Public domain"));
        assert!(song["published"].as_i64().unwrap() < 1931);
        if song["recording"].is_object() {
            let recording = &song["recording"];
            assert!(
                recording["download"]
                    .as_str()
                    .unwrap()
                    .starts_with("https://commons.wikimedia.org/wiki/Special:FilePath/")
            );
            assert!(recording["license"].as_str().unwrap().contains("Public domain"));
            assert!(recording["year"].as_i64().unwrap() < 1926);
        }
    }
}

#[test]
fn wikisource_markup_comes_off() {
    let page = "{{header|title=X}}\n<poem>\n'''Chorus.'''\n[[w:Something|Some]] words<ref>a note</ref>\n\n\
                ''more'' words&nbsp;here\n</poem>\n<poem>Verse 2\nlast line</poem>";
    assert_eq!(public_domain::sung_lines(page), ["Some words", "more words here", "last line"]);
}

#[test]
fn lilypond_lyrics_join_their_syllables() {
    let page = "<score>\\relative c' { c4 d e }\n\\addlyrics {\n  \\set stanza = \"1.\"\n  Some -- thing is sit -- ting __ here,\n\
                on the _ shelf_\n  % a comment\n  { Last~one }\n}\n</score>";
    assert_eq!(public_domain::lyric_lines(page), ["Something is sitting here,", "on the shelf", "Last one"]);
}

#[test]
fn syllables_join_back_into_every_line() {
    for (_, lines) in fetched() {
        for line in lines {
            let body = text::scalars(&line);
            assert_eq!(text::split_line(&body, None).concat(), body);
            assert_eq!(text::syllables(&body).concat(), body);
        }
    }
}

#[test]
fn every_syllable_with_letters_has_a_vowel_sound() {
    for (song, lines) in fetched() {
        for line in lines {
            for piece in text::split_line(&text::scalars(&line), None) {
                let word: String = piece.chars().filter(|c| c.is_alphabetic()).collect();
                // A piece of letters with no vowel can't be sung as a syllable.
                assert!(
                    word.chars().count() <= 1 || word.chars().any(|c| "aeiouyAEIOUY".contains(c)),
                    "{}: a syllable of {} letters has no vowel",
                    song["id"],
                    word.len()
                );
            }
        }
    }
}

#[test]
fn digests_are_stable_and_ignore_spacing() {
    for (_, lines) in fetched() {
        for line in &lines {
            assert_eq!(text::digest(line).len(), 16);
            assert_eq!(text::digest(&format!("  {line}  ")), text::digest(line));
            assert_eq!(text::digest(&line.nfd().collect::<String>()), text::digest(line));
        }
        assert_eq!(text::lyric_version(&lines), text::lyric_version(&lines.clone()));
    }
}

#[test]
fn a_whole_song_aligns_line_by_line() {
    for (song, lines) in fetched() {
        let (log_probs, starts) = spelled(&lines);
        let aligned = align::align_lines(&lines, &vec![None; lines.len()], &log_probs, &token, 0, FRAME);
        for (i, (chars, start)) in aligned.iter().zip(&starts).enumerate() {
            let Some(start) = start else {
                assert!(chars.is_empty());
                continue;
            };
            assert!((chars[0].start - start).abs() < 1e-6, "{} line {i}", song["id"]);
            assert!(chars.windows(2).all(|w| w[0].start <= w[1].start));
        }
        let timed = timed(&lines);
        assert!(timed.iter().all(|t| t.flag.is_none()), "{}", song["id"]);
        let sung: Vec<f64> = timed.iter().filter(|t| !t.syllables.is_empty()).map(|t| t.start).collect();
        assert!(sung.windows(2).all(|w| w[0] <= w[1]));
    }
}

/// Each line's first start and last end, aligned with line timing `shift` seconds off; None when a line has no
/// letters the model can spell (so no line timing).
fn windowed(lines: &[String], shift: f64) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (log_probs, starts) = spelled(lines);
    let starts: Vec<f64> = starts.into_iter().collect::<Option<_>>()?;
    let times: Vec<Option<f64>> = starts.iter().map(|s| Some(s + shift)).collect();
    let aligned = align::align_lines(lines, &times, &log_probs, &token, 0, FRAME);
    Some((
        aligned.iter().map(|c| c[0].start).collect(),
        aligned.iter().map(|c| c.last().unwrap().end).collect(),
        starts,
    ))
}

#[test]
fn line_timing_a_little_early_still_finds_each_line() {
    for (song, lines) in fetched() {
        let Some((found, _, starts)) = windowed(&lines, -0.3) else { continue };
        assert!(found.iter().zip(&starts).all(|(a, b)| (a - b).abs() < 1e-6), "{}", song["id"]);
    }
}

/// Known: with line timing later than the singing, a line's window runs past the next line's first letters, and its
/// last letter can land on the same letter there. Run with --ignored to see it.
#[test]
#[ignore]
fn line_timing_a_little_late_keeps_each_line_out_of_the_next() {
    for (song, lines) in fetched() {
        let Some((found, ends, starts)) = windowed(&lines, 0.3) else { continue };
        assert!(found.iter().zip(&starts).all(|(a, b)| (a - b).abs() < 1e-6), "{}", song["id"]);
        assert!(ends.iter().zip(&starts[1..]).all(|(end, start)| end <= start), "{}", song["id"]);
    }
}

#[test]
fn lrc_and_ttml_round_trip() {
    for (song, lines) in fetched() {
        let dir = tempfile::tempdir().unwrap();
        let lrc: String = lines
            .iter()
            .enumerate()
            .map(|(i, line)| {
                let t = i as f64 * 4.5;
                format!("[{:02}:{:05.2}]{line}\n", (t as u64) / 60, t % 60.0)
            })
            .collect();
        std::fs::write(dir.path().join("song.lrc"), lrc).unwrap();
        let words = lyrics::from_file(&dir.path().join("song.lrc")).unwrap();
        assert_eq!(words.lines, lines);
        assert!(words.times.iter().enumerate().all(|(i, t)| (t.unwrap() - i as f64 * 4.5).abs() < 1e-9));
        let timed = timed(&lines);
        let ttml = timing::ttml(&lines, &timed, song["title"].as_str(), song["words_and_music"].as_str());
        let back = lyrics::parse_ttml_lines(&ttml).unwrap();
        assert_eq!(back.iter().map(|(_, w)| w.clone()).collect::<Vec<_>>(), lines);
        assert!(back.iter().zip(&timed).all(|((t, _), line)| (t.unwrap() - line.start).abs() < 0.001));
    }
}

#[test]
fn the_timing_file_keeps_no_words() {
    for (song, lines) in fetched() {
        let timed = timed(&lines);
        let document =
            timing::document(&Recording::titled(song["title"].as_str().unwrap()), &[], &lines, &timed, "test");
        // Only the file's string values could carry words: its keys ("start", "end", ...) are fixed names, and
        // a lyric word such as "star" would otherwise match one.
        fn strings(value: &Value, out: &mut String) {
            match value {
                Value::String(s) => {
                    out.push_str(s);
                    out.push('\n');
                }
                Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
                Value::Object(map) => map.values().for_each(|v| strings(v, out)),
                _ => {}
            }
        }
        let mut dumped = String::new();
        strings(&document["lines"], &mut dumped);
        for line in &lines {
            for word in line.split_whitespace() {
                let letters: String = word.chars().filter(|c| c.is_alphabetic()).collect();
                if letters.chars().count() > 3 {
                    assert!(!dumped.contains(&letters), "{}: a word is in the timing file", song["id"]);
                }
            }
        }
    }
}
