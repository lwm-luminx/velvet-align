//! The recording's MusicBrainz identity from MusicBrainz's web service, the same order as StaffKit's
//! `SongIdentifier`: the file's MusicBrainz tag, else its ISRC (the recording closest in length), else a search by
//! artist and title (score 90 or more, length within 10 seconds). The recording's MBID goes into the timing file, so
//! Velvet Display shares a venue's own copy of a song by it and any venue whose copy is the same recording finds it.
//!
//! MusicBrainz asks for at most one request a second and a User-Agent that names the client; this one names the
//! tool and audiencekit.com, never a person. A local mirror (`--musicbrainz-server`) has no limit. The AcoustID web
//! service is free only for non-commercial use, so it isn't called.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::Value;

use crate::timing::{Recording, WorkLink, isrc_code};

pub const SERVER: &str = "https://musicbrainz.org/ws/2";
pub const USER_AGENT: &str = concat!("velvet-align/", env!("CARGO_PKG_VERSION"), " ( https://audiencekit.com )");
const INTERVAL: Duration = Duration::from_millis(1100);
const BACKOFF: [u64; 4] = [2, 4, 8, 16];
pub const MIN_SCORE: f64 = 90.0;
pub const LENGTH_SLACK: f64 = 10.0;

static MBID: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}").unwrap());
static LUCENE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"([+\-&|!(){}\[\]^"~*?:\\/])"#).unwrap());
static SPOTIFY_TRACK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"open\.spotify\.com/track/([A-Za-z0-9]{22})").unwrap());

/// Where the client's requests go: MusicBrainz over HTTP, or a canned answer in tests.
pub type Transport = Box<dyn FnMut(&str) -> Result<Option<Value>, String> + Send>;

/// MusicBrainz's web service, one request at a time and at most one a second (none for a local mirror).
pub struct Client {
    pub server: String,
    interval: Duration,
    backoff_unit: Duration,
    last: Option<Instant>,
    transport: Option<Transport>,
}

impl Client {
    pub fn new(server: Option<&str>) -> Client {
        let server = server.unwrap_or(SERVER).trim_end_matches('/').to_string();
        let interval = if server == SERVER { INTERVAL } else { Duration::ZERO };
        Client { server, interval, backoff_unit: Duration::from_secs(1), last: None, transport: None }
    }

    /// A client whose requests (full URLs) are answered by `transport`, with no waiting: for tests.
    pub fn with_transport(server: Option<&str>, transport: Transport) -> Client {
        let mut client = Client::new(server);
        client.interval = Duration::ZERO;
        client.transport = Some(transport);
        client
    }

    pub fn url(&self, path: &str, query: &[(&str, &str)]) -> String {
        let mut pairs: Vec<(&str, &str)> = query.to_vec();
        pairs.push(("fmt", "json"));
        let encoded: Vec<String> = pairs.iter().map(|(k, v)| format!("{}={}", form(k), form(v))).collect();
        format!("{}/{path}?{}", self.server, encoded.join("&"))
    }

    /// The JSON reply, or None for not found. MusicBrainz answers 503 when it's busy or we're too fast: each one is
    /// tried again after 2, 4, 8 and 16 seconds, as are timeouts and dropped connections, before giving up.
    pub fn get(&mut self, path: &str, query: &[(&str, &str)]) -> Result<Option<Value>, String> {
        let url = self.url(path, query);
        if let Some(transport) = self.transport.as_mut() {
            return transport(&url);
        }
        #[allow(clippy::needless_range_loop)] // the last attempt has no pause after it
        for attempt in 0..=BACKOFF.len() {
            self.wait();
            let result = ureq::get(&url)
                .header("User-Agent", USER_AGENT)
                .header("Accept", "application/json")
                .config()
                .timeout_global(Some(Duration::from_secs(20)))
                .http_status_as_error(false)
                .build()
                .call();
            match result {
                Ok(mut reply) => {
                    let status = reply.status().as_u16();
                    if status == 404 {
                        return Ok(None);
                    }
                    if status < 400 {
                        return reply.body_mut().read_json::<Value>().map(Some).map_err(|e| e.to_string());
                    }
                    if ![429, 500, 502, 503, 504].contains(&status) || attempt == BACKOFF.len() {
                        return Err(format!("HTTP {status} from {url}"));
                    }
                }
                Err(error) => {
                    if attempt == BACKOFF.len() {
                        return Err(error.to_string());
                    }
                }
            }
            std::thread::sleep(self.backoff_unit * BACKOFF[attempt] as u32);
        }
        Ok(None)
    }

    fn wait(&mut self) {
        if let Some(last) = self.last {
            let pause = (last + self.interval).saturating_duration_since(Instant::now());
            if !pause.is_zero() {
                std::thread::sleep(pause);
            }
        }
        self.last = Some(Instant::now());
    }

    pub fn recording(&mut self, mbid: &str) -> Result<Option<Value>, String> {
        self.get(&format!("recording/{mbid}"), &[("inc", "artist-credits+isrcs+work-rels+url-rels")])
    }

    pub fn by_isrc(&mut self, isrc: &str) -> Result<Vec<Value>, String> {
        let found = self.get(&format!("isrc/{isrc}"), &[("inc", "artist-credits")])?;
        Ok(list(found.as_ref(), "recordings"))
    }

    pub fn search(&mut self, title: &str, artist: &str, limit: usize) -> Result<Vec<Value>, String> {
        let query = format!(r#"recording:"{}" AND artist:"{}""#, quoted(title), quoted(artist));
        let limit = limit.to_string();
        let found = self.get("recording", &[("query", &query), ("limit", &limit)])?;
        Ok(list(found.as_ref(), "recordings"))
    }
}

fn list(found: Option<&Value>, key: &str) -> Vec<Value> {
    found.and_then(|f| f.get(key)).and_then(Value::as_array).cloned().unwrap_or_default()
}

/// Form encoding as Python's `urllib.parse.urlencode` (quote_plus) writes it.
fn form(value: &str) -> String {
    let mut out = String::new();
    for b in value.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// A phrase for MusicBrainz's Lucene search, its special characters escaped.
pub fn quoted(value: &str) -> String {
    LUCENE.replace_all(value, r"\$1").into_owned()
}

/// The MBID in a bare id or a musicbrainz.org link.
pub fn mbid(value: Option<&str>) -> Option<String> {
    MBID.find(&value.unwrap_or("").to_lowercase()).map(|m| m.as_str().to_string())
}

pub fn artist(entry: &Value) -> Option<String> {
    let credits = entry.get("artist-credit").and_then(Value::as_array)?;
    let s = |c: &Value, k: &str| c.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let name: String = credits.iter().map(|c| s(c, "name") + &s(c, "joinphrase")).collect();
    let name = name.trim();
    (!name.is_empty()).then(|| name.to_string())
}

pub fn kind_from(attributes: &[String]) -> &'static str {
    let has = |a: &str| attributes.iter().any(|x| x == a);
    if has("medley") {
        "medley"
    } else if has("cover") {
        "cover"
    } else if has("live") {
        "variant"
    } else {
        "original"
    }
}

/// The recording's "performance" relations as work links: medley and cover attributes become those kinds, live a
/// variant.
pub fn works(entry: &Value) -> Vec<WorkLink> {
    let mut out = vec![];
    for relation in entry.get("relations").and_then(Value::as_array).into_iter().flatten() {
        let Some(work) = relation.get("work").filter(|w| w.is_object()) else { continue };
        if relation.get("target-type").and_then(Value::as_str) != Some("work") {
            continue;
        }
        let attributes: Vec<String> = relation
            .get("attributes")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_lowercase)).collect())
            .unwrap_or_default();
        let mut link = WorkLink::new(work.get("title").and_then(Value::as_str).unwrap_or(""), kind_from(&attributes));
        link.iswc = work
            .get("iswcs")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .map(String::from);
        link.musicbrainz_work_id = work.get("id").and_then(Value::as_str).map(String::from);
        out.push(link);
    }
    out
}

/// Spotify tracks MusicBrainz links to the recording (its "free streaming" URLs).
pub fn spotify_track_ids(entry: &Value) -> Vec<String> {
    let mut found: Vec<String> = vec![];
    for relation in entry.get("relations").and_then(Value::as_array).into_iter().flatten() {
        let resource = relation.pointer("/url/resource").and_then(Value::as_str).unwrap_or("");
        if relation.get("target-type").and_then(Value::as_str) == Some("url")
            && let Some(m) = SPOTIFY_TRACK.captures(resource)
            && !found.iter().any(|f| f == &m[1])
        {
            found.push(m[1].to_string());
        }
    }
    found
}

/// The entry closest in length to the file (any, when the length isn't known), within `LENGTH_SLACK`.
fn closest(entries: Vec<Value>, duration: Option<f64>) -> Option<Value> {
    let first = entries.first()?.clone();
    let Some(duration) = duration.filter(|d| *d > 0.0) else { return Some(first) };
    let off = |e: &Value| match e.get("length").and_then(Value::as_f64).filter(|l| *l != 0.0) {
        Some(length) => (length / 1000.0 - duration).abs(),
        None => LENGTH_SLACK,
    };
    // The first of the closest, as Python's min() picks.
    let mut best = first;
    for e in entries.iter().skip(1) {
        if off(e) < off(&best) {
            best = e.clone();
        }
    }
    (off(&best) <= LENGTH_SLACK).then_some(best)
}

/// Fills the recording's MBID (and its ISRC and artist when the file had none) from MusicBrainz; returns how it was
/// found ("musicbrainz-tag", "isrc", "search") and the recording's works, or None when no recording fits.
pub fn identify(recording: &mut Recording, client: &mut Client) -> Result<Option<(String, Vec<WorkLink>)>, String> {
    let mut method = "";
    let mut found: Option<Value> = None;
    if let Some(known) = mbid(recording.musicbrainz_recording_id.as_deref()) {
        method = "musicbrainz-tag";
        found = client.recording(&known)?;
    }
    if found.is_none()
        && let Some(isrc) = recording.isrc.as_deref().filter(|i| !i.is_empty())
        && let Some(pick) = closest(client.by_isrc(&isrc_code(isrc))?, recording.duration)
    {
        method = "isrc";
        let id = pick.get("id").and_then(Value::as_str).unwrap_or("").to_string();
        found = Some(client.recording(&id)?.unwrap_or(pick));
    }
    if found.is_none()
        && !recording.title.is_empty()
        && let Some(artist) = recording.artist.clone().filter(|a| !a.is_empty())
    {
        let hits: Vec<Value> = client
            .search(&recording.title, &artist, 5)?
            .into_iter()
            .filter(|h| h.get("score").and_then(Value::as_f64).unwrap_or(0.0) >= MIN_SCORE)
            .collect();
        if let Some(pick) = closest(hits, recording.duration) {
            method = "search";
            let id = pick.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            found = Some(client.recording(&id)?.unwrap_or(pick));
        }
    }
    let Some(found) = found else { return Ok(None) };
    let Some(id) = found.get("id").and_then(Value::as_str).filter(|i| !i.is_empty()) else { return Ok(None) };
    recording.musicbrainz_recording_id = Some(id.to_string());
    if recording.artist.as_deref().is_none_or(str::is_empty) {
        recording.artist = artist(&found);
    }
    let isrcs = found.get("isrcs").and_then(Value::as_array).cloned().unwrap_or_default();
    if recording.isrc.as_deref().is_none_or(str::is_empty) && isrcs.len() == 1 {
        recording.isrc = isrcs[0].as_str().map(String::from);
    }
    for track in spotify_track_ids(&found) {
        if !recording.spotify_track_ids.contains(&track) {
            recording.spotify_track_ids.push(track);
        }
    }
    Ok(Some((method.to_string(), works(&found))))
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use serde_json::json;

    use super::*;

    fn serve_sequence(responses: Vec<(u16, &'static str)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/ws/2", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&stream);
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                    head.push_str(&line);
                }
                requests.push(head);
                let reason = match status {
                    200 => "OK",
                    400 => "Bad Request",
                    404 => "Not Found",
                    429 => "Too Many Requests",
                    503 => "Service Unavailable",
                    _ => "Status",
                };
                let reply = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(reply.as_bytes()).unwrap();
            }
            requests
        });
        (base, handle)
    }

    #[test]
    fn http_get_handles_200_404_400_and_retries_429_and_503() {
        let (base, handle) = serve_sequence(vec![
            (200, r#"{"id":"abc"}"#),
            (404, r#"{"error":"Not Found"}"#),
            (400, r#"{"error":"Bad Request"}"#),
            (429, r#"{"error":"Rate limit"}"#),
            (503, r#"{"error":"Busy"}"#),
            (200, r#"{"id":"recovered"}"#),
        ]);
        let mut client = Client::new(Some(&base));
        client.backoff_unit = Duration::from_millis(1);

        assert_eq!(client.get("recording/abc", &[]).unwrap(), Some(json!({"id": "abc"})));
        assert_eq!(client.get("recording/missing", &[]).unwrap(), None);
        let bad = client.get("recording/bad", &[]).unwrap_err();
        assert!(bad.starts_with("HTTP 400 from "), "{bad}");
        assert_eq!(client.get("recording/retry", &[]).unwrap(), Some(json!({"id": "recovered"})));

        let requests = handle.join().unwrap();
        assert_eq!(requests.len(), 6);
        let first_lower = requests[0].to_ascii_lowercase();
        assert!(first_lower.contains(&format!("user-agent: {}", USER_AGENT.to_ascii_lowercase())));
        assert!(first_lower.contains("accept: application/json"));
    }

    #[test]
    fn http_get_gives_up_after_exhausting_503_retries_and_wait_rate_limits() {
        let (base, handle) = serve_sequence(vec![(503, "{}"); BACKOFF.len() + 1]);
        let mut client = Client::new(Some(&base));
        client.backoff_unit = Duration::from_millis(1);
        let err = client.get("recording/down", &[]).unwrap_err();
        assert!(err.starts_with("HTTP 503 from "), "{err}");
        assert_eq!(handle.join().unwrap().len(), BACKOFF.len() + 1);

        client.interval = Duration::from_millis(35);
        client.last = None;
        let start = Instant::now();
        client.wait();
        client.wait();
        assert!(start.elapsed() >= Duration::from_millis(30));
    }
}
