//! Where the words come from: the venue's own file (LRC, TTML or text, in Velvet Display's Lyrics folder or given on
//! the command line), else Musixmatch with the venue's key (used for the alignment and never written down), else
//! AudienceKit's by way of Velvet Display (`proxy`). Lyrics are never scraped.

use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Debug, PartialEq)]
pub struct Lyrics {
    pub lines: Vec<String>,
    /// Each line's start from line timing, when the source had it: the aligner works line by line inside these and
    /// checks its result against them.
    pub times: Vec<Option<f64>>,
    /// Whether the words are the venue's own, so a TTML copy with the words may be kept.
    pub venue_owned: bool,
    pub source: String,
}

impl Lyrics {
    pub fn timed(lines: Vec<(f64, String)>, venue_owned: bool, source: &str) -> Lyrics {
        let (times, lines): (Vec<_>, Vec<_>) = lines.into_iter().map(|(t, w)| (Some(t), w)).unzip();
        Lyrics { lines, times, venue_owned, source: source.into() }
    }

    pub fn plain(lines: Vec<String>, venue_owned: bool, source: &str) -> Lyrics {
        let times = vec![None; lines.len()];
        Lyrics { lines, times, venue_owned, source: source.into() }
    }
}

static STAMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\[(\d+):(\d{1,2}(?:[.:]\d+)?)\]").unwrap());
static OFFSET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^\[offset:\s*([+-]?\d+)\s*\]").unwrap());

/// `[mm:ss.xx] words` lines (several stamps on a repeated line), `[offset:±ms]` applied, tags skipped.
pub fn parse_lrc(text: &str) -> Vec<(f64, String)> {
    let mut lines: Vec<(f64, String)> = vec![];
    let mut offset = 0.0;
    for raw in text.lines() {
        let mut rest = raw.trim();
        let mut stamps: Vec<f64> = vec![];
        while rest.starts_with('[') {
            if let Some(m) = STAMP.captures(rest) {
                let minutes: f64 = m[1].parse().unwrap_or(0.0);
                let seconds: f64 = m[2].replace(':', ".").parse().unwrap_or(0.0);
                stamps.push(minutes * 60.0 + seconds);
                rest = &rest[m.get(0).unwrap().end()..];
                continue;
            }
            if let Some(m) = OFFSET.captures(rest) {
                offset = -m[1].parse::<f64>().unwrap_or(0.0) / 1000.0;
            }
            match rest.find(']') {
                Some(close) => rest = &rest[close + 1..],
                None => break,
            }
        }
        lines.extend(stamps.into_iter().map(|s| (s, rest.trim().to_string())));
    }
    let mut out: Vec<(f64, String)> = lines.into_iter().map(|(t, w)| ((t + offset).max(0.0), w)).collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Each `<p>`'s begin and text.
pub fn parse_ttml_lines(text: &str) -> Result<Vec<(Option<f64>, String)>, String> {
    let doc = roxmltree::Document::parse(text).map_err(|e| e.to_string())?;
    let space = Regex::new(r"\s+").unwrap();
    Ok(doc
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "p")
        .map(|p| {
            let words: String = p.descendants().filter(|n| n.is_text()).map(|n| n.text().unwrap_or("")).collect();
            (ttml_seconds(p.attribute("begin")), space.replace_all(&words, " ").trim().to_string())
        })
        .collect())
}

fn ttml_seconds(value: Option<&str>) -> Option<f64> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    for (suffix, scale) in [("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)] {
        if let Some(number) = value.strip_suffix(suffix) {
            return number.parse::<f64>().ok().map(|n| n * scale);
        }
    }
    let mut total = 0.0;
    for part in value.split(':') {
        total = total * 60.0 + part.parse::<f64>().ok()?;
    }
    Some(total)
}

pub fn from_file(path: &Path) -> Result<Lyrics, String> {
    let content = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let suffix = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    Ok(match suffix.as_str() {
        "lrc" => Lyrics::timed(parse_lrc(&content), true, "venue-lrc"),
        "ttml" | "xml" => {
            let timed = parse_ttml_lines(&content).map_err(|e| format!("{}: {e}", path.display()))?;
            let (times, lines): (Vec<_>, Vec<_>) = timed.into_iter().unzip();
            Lyrics { lines, times, venue_owned: true, source: "venue-ttml".into() }
        }
        _ => Lyrics::plain(non_empty_lines(&content), true, "venue-text"),
    })
}

pub fn non_empty_lines(text: &str) -> Vec<String> {
    text.lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect()
}

/// A name for matching files: case folded, accents dropped, letters and digits only.
pub fn normalized_name(name: &str) -> String {
    name.to_lowercase().nfkd().filter(|c| c.is_alphanumeric()).collect()
}

const SUFFIXES: [&str; 3] = ["lrc", "ttml", "txt"];

/// The venue's file for the song, named as Velvet Display looks for it.
pub fn from_folder(folder: &Path, title: Option<&str>, artist: Option<&str>, spotify_ids: &[String]) -> Option<Lyrics> {
    let entries = std::fs::read_dir(folder).ok()?;
    let files: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| SUFFIXES.contains(&e.to_string_lossy().to_lowercase().as_str())))
        .collect();
    let mut names: Vec<String> = spotify_ids.to_vec();
    if let (Some(t), Some(a)) = (title.filter(|t| !t.is_empty()), artist.filter(|a| !a.is_empty())) {
        names.push(format!("{a} - {t}"));
    }
    if let Some(t) = title.filter(|t| !t.is_empty()) {
        names.push(t.to_string());
    }
    for name in names.iter().map(|n| normalized_name(n)) {
        // A timed file first: LRC, then TTML, then plain text.
        for suffix in SUFFIXES {
            for file in &files {
                let ext = file.extension().unwrap().to_string_lossy().to_lowercase();
                let stem = file.file_stem().unwrap_or_default().to_string_lossy();
                if ext == suffix && normalized_name(&stem) == name {
                    return from_file(file).ok();
                }
            }
        }
    }
    None
}

/// Musixmatch's synced lyrics (`matcher.subtitle.get`), else its plain lyrics (`matcher.lyrics.get`), with the
/// venue's key. Not venue-owned: never written anywhere.
pub fn from_musixmatch(title: &str, artist: Option<&str>, duration: Option<f64>, key: Option<&str>) -> Option<Lyrics> {
    from_musixmatch_at("https://api.musixmatch.com/ws/1.1", title, artist, duration, key)
}

fn from_musixmatch_at(
    base_url: &str,
    title: &str,
    artist: Option<&str>,
    duration: Option<f64>,
    key: Option<&str>,
) -> Option<Lyrics> {
    let key = key.map(String::from).or_else(|| std::env::var("MUSIXMATCH_API_KEY").ok()).filter(|k| !k.is_empty())?;
    if title.is_empty() {
        return None;
    }
    let base = base_url.trim_end_matches('/');
    let mut query = vec![("q_track", title.to_string()), ("apikey", key.clone()), ("subtitle_format", "lrc".into())];
    if let Some(a) = artist {
        query.push(("q_artist", a.into()));
    }
    if let Some(d) = duration.filter(|d| *d > 0.0) {
        query.push(("f_subtitle_length", format!("{}", d.round_ties_even() as i64)));
        query.push(("f_subtitle_length_max_deviation", "3".into()));
    }
    let body = get_json(&format!("{base}/matcher.subtitle.get"), &query);
    let subtitle =
        body.as_ref().and_then(|b| b.pointer("/message/body/subtitle/subtitle_body")).and_then(Value::as_str);
    if let Some(subtitle) = subtitle.filter(|s| !s.is_empty()) {
        let timed = parse_lrc(subtitle);
        if !timed.is_empty() {
            return Some(Lyrics::timed(timed, false, "musixmatch"));
        }
    }
    let mut query = vec![("q_track", title.to_string()), ("apikey", key)];
    if let Some(a) = artist {
        query.push(("q_artist", a.into()));
    }
    let body = get_json(&format!("{base}/matcher.lyrics.get"), &query)?;
    let words = body.pointer("/message/body/lyrics/lyrics_body").and_then(Value::as_str).filter(|w| !w.is_empty())?;
    // The footer starts at its row of asterisks.
    let lines = non_empty_lines(words.split("*******").next().unwrap_or(""));
    (!lines.is_empty()).then(|| Lyrics::plain(lines, false, "musixmatch"))
}

fn get_json(url: &str, query: &[(&str, String)]) -> Option<Value> {
    let mut request = ureq::get(url);
    for (k, v) in query {
        request = request.query(*k, v);
    }
    let mut reply = request.call().ok()?;
    reply.body_mut().read_json::<Value>().ok()
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use serde_json::json;

    use super::*;

    fn serve_musixmatch(bodies: Vec<Value>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/ws/1.1", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut request_lines = Vec::new();
            for body in bodies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&stream);
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                request_lines.push(first.trim().to_string());
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                let text = body.to_string();
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }
            request_lines
        });
        (base, handle)
    }

    #[test]
    fn musixmatch_handles_missing_keys_synced_lrc_and_plain_disclaimer_stripping() {
        // Missing/empty key or empty title never hits the network.
        assert!(from_musixmatch_at("http://127.0.0.1:1/ws/1.1", "Song", None, None, Some("")).is_none());
        assert!(from_musixmatch_at("http://127.0.0.1:1/ws/1.1", "", Some("Artist"), Some(180.0), Some("k")).is_none());

        // 1) Synced LRC from matcher.subtitle.get, then 2) empty subtitle -> fallback to matcher.lyrics.get.
        let (base, handle) = serve_musixmatch(vec![
            json!({
                "message": {
                    "body": {
                        "subtitle": {
                            "subtitle_body": "[00:05.00]First synced line\n[00:08.50]Second synced line\n"
                        }
                    }
                }
            }),
            json!({"message": {"body": {"subtitle": {"subtitle_body": ""}}}}),
            json!({
                "message": {
                    "body": {
                        "lyrics": {
                            "lyrics_body": "Plain line one\n\nPlain line two\n...\n\n******* This Lyrics is NOT for Commercial use *******\n(1409624999999)"
                        }
                    }
                }
            }),
        ]);

        let synced = from_musixmatch_at(&base, "My Song", Some("My Artist"), Some(184.4), Some("secret")).unwrap();
        assert!(!synced.venue_owned);
        assert_eq!(synced.source, "musixmatch");
        assert_eq!(synced.lines, ["First synced line", "Second synced line"]);
        assert_eq!(synced.times, [Some(5.0), Some(8.5)]);

        let plain = from_musixmatch_at(&base, "Plain Song", Some("Singer"), None, Some("secret")).unwrap();
        assert!(!plain.venue_owned);
        assert_eq!(plain.source, "musixmatch");
        assert_eq!(plain.lines, ["Plain line one", "Plain line two", "..."]);
        assert_eq!(plain.times, [None, None, None]);

        let reqs = handle.join().unwrap();
        assert_eq!(reqs.len(), 3);
        assert!(reqs[0].starts_with("GET /ws/1.1/matcher.subtitle.get?"));
        assert!(reqs[0].contains("f_subtitle_length=184"));
        assert!(reqs[0].contains("f_subtitle_length_max_deviation=3"));
        assert!(reqs[1].starts_with("GET /ws/1.1/matcher.subtitle.get?"));
        assert!(reqs[2].starts_with("GET /ws/1.1/matcher.lyrics.get?"));
    }
}
