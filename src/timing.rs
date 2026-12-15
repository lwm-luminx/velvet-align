//! From character times to Velvet JSON (`velvet-syllables/1`), the timing file Velvet Display reads (StaffKit's
//! `SyllableTiming`): the recording's identity, its works, the lyric and model versions, and each line's digest,
//! times and syllables (lengths in the line's NFC scalars), never the words.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::text;

pub const FORMAT: &str = "velvet-syllables/1";
/// Below this mean character probability a syllable is a guess; a line mostly of guesses is flagged as a mismatch
/// (the audio sings something other than these words there: a cover's changed line, a skipped verse).
pub const LOW_CONFIDENCE: f64 = 0.35;
/// A line whose aligned start is this far from the line timing it was checked against is flagged as drift.
pub const DRIFT_SECONDS: f64 = 1.5;

/// Rounds to 3 decimals the way Python's `round(x, 3)` does (banker's rounding, zero heap allocations).
pub fn round3(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let rounded = (x * 1000.0).round_ties_even() / 1000.0;
    if rounded == 0.0 { 0.0 } else { rounded }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    pub title: String,
    pub artist: Option<String>,
    pub album: Option<String>,
    pub isrc: Option<String>,
    #[serde(alias = "musicbrainzRecordingId")]
    pub musicbrainz_recording_id: Option<String>,
    pub fingerprint: Option<String>,
    pub duration: Option<f64>,
    #[serde(default)]
    pub spotify_track_ids: Vec<String>,
    pub barcode: Option<String>,
    pub artwork_url: Option<String>,
}

impl Recording {
    pub fn titled(title: impl Into<String>) -> Recording {
        Recording { title: title.into(), ..Default::default() }
    }

    /// The same identity as StaffKit's `MediaRecording.key`: MBID, else ISRC, else fingerprint, else title, artist
    /// and album. Never a file hash.
    pub fn key(&self) -> String {
        if let Some(mbid) = self.musicbrainz_recording_id.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
            return format!("mbid:{}", mbid.to_lowercase());
        }
        if let Some(isrc) = &self.isrc {
            let isrc = isrc_code(isrc);
            if !isrc.is_empty() {
                return format!("isrc:{isrc}");
            }
        }
        if let Some(fp) = self.fingerprint.as_deref().filter(|f| !f.is_empty()) {
            return format!("fp:{}", text::sha(fp, 24));
        }
        let fallback = [Some(self.title.as_str()), self.artist.as_deref(), self.album.as_deref()]
            .iter()
            .map(|p| text::normalized(p.unwrap_or("")))
            .collect::<Vec<_>>()
            .join("|");
        format!("meta:{}", text::sha(&fallback, 24))
    }

    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("title".into(), json!(self.title));
        for (key, value) in [
            ("artist", &self.artist),
            ("album", &self.album),
            ("isrc", &self.isrc),
            ("musicbrainzRecordingId", &self.musicbrainz_recording_id),
            ("fingerprint", &self.fingerprint),
        ] {
            if let Some(v) = value {
                out.insert(key.into(), json!(v));
            }
        }
        if let Some(d) = self.duration {
            out.insert("duration".into(), json!(d));
        }
        if !self.spotify_track_ids.is_empty() {
            out.insert("spotifyTrackIds".into(), json!(self.spotify_track_ids));
        }
        if self.barcode.is_some() || self.artwork_url.is_some() {
            let mut release = Map::new();
            if let Some(b) = &self.barcode {
                release.insert("barcode".into(), json!(b));
            }
            if let Some(a) = &self.artwork_url {
                release.insert("artworkUrl".into(), json!(a));
            }
            out.insert("release".into(), Value::Object(release));
        }
        Value::Object(out)
    }
}

/// Letters and digits only, upper case.
pub fn isrc_code(isrc: &str) -> String {
    isrc.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_uppercase()
}

pub const KINDS: [&str; 5] = ["original", "cover", "variant", "medley", "mashup"];

/// How the recording performs a work (StaffKit's `RecordingWorkLink`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkLink {
    pub title: String,
    #[serde(default = "original")]
    pub kind: String,
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub iswc: Option<String>,
    pub musicbrainz_work_id: Option<String>,
    pub lyrics: Option<String>,
}

fn original() -> String {
    "original".into()
}

impl WorkLink {
    pub fn new(title: impl Into<String>, kind: &str) -> WorkLink {
        WorkLink {
            title: title.into(),
            kind: kind.into(),
            start: None,
            end: None,
            iswc: None,
            musicbrainz_work_id: None,
            lyrics: None,
        }
    }

    /// `title=Bring Him Home,kind=medley,start=0,end=105,iswc=T-...,mbid=...`
    pub fn parse(spec: &str) -> Result<WorkLink, String> {
        let mut values: HashMap<String, String> = HashMap::new();
        for part in spec.split(',') {
            if let Some((k, v)) = part.split_once('=') {
                values.insert(k.trim().to_lowercase(), v.trim().to_string());
            }
        }
        let kind = values.get("kind").cloned().unwrap_or_else(original);
        if !KINDS.contains(&kind.as_str()) {
            return Err(format!("kind must be one of {}", KINDS.join(", ")));
        }
        let number = |k: &str| -> Result<Option<f64>, String> {
            match values.get(k).filter(|v| !v.is_empty()) {
                Some(v) => v.parse().map(Some).map_err(|_| format!("{k} must be a number of seconds")),
                None => Ok(None),
            }
        };
        Ok(WorkLink {
            title: values.get("title").cloned().unwrap_or_default(),
            kind,
            start: number("start")?,
            end: number("end")?,
            iswc: values.get("iswc").cloned(),
            musicbrainz_work_id: values.get("mbid").cloned(),
            lyrics: None,
        })
    }

    pub fn to_json(&self) -> Value {
        let mut work = Map::new();
        work.insert("title".into(), json!(self.title));
        if let Some(v) = self.iswc.as_ref().filter(|v| !v.is_empty()) {
            work.insert("iswc".into(), json!(v));
        }
        if let Some(v) = self.musicbrainz_work_id.as_ref().filter(|v| !v.is_empty()) {
            work.insert("musicbrainzWorkId".into(), json!(v));
        }
        if let Some(v) = self.lyrics.as_ref().filter(|v| !v.is_empty()) {
            work.insert("lyrics".into(), json!(v));
        }
        let mut out = Map::new();
        out.insert("work".into(), Value::Object(work));
        out.insert("kind".into(), json!(self.kind));
        if let Some(s) = self.start {
            out.insert("start".into(), json!(s));
        }
        if let Some(e) = self.end {
            out.insert("end".into(), json!(e));
        }
        Value::Object(out)
    }
}

/// One aligned character of a line: its index in the line's NFC scalars, when it's sung, how sure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharTime {
    pub index: usize,
    pub start: f64,
    pub end: f64,
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Syllable {
    pub length: usize,
    pub start: f64,
    pub end: f64,
    pub confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub midi: Option<u8>,
    /// Original estimated pitch before transposition; fractional MIDI retains tuning detail.
    #[serde(rename = "originalMidi", skip_serializing_if = "Option::is_none", default)]
    pub original_midi: Option<f64>,
    #[serde(rename = "originalNote", skip_serializing_if = "Option::is_none", default)]
    pub original_note: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MelodyKey {
    pub detected_key: String,
    pub transpose_semitones: i32,
    pub target_key: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub digest: String,
    pub start: f64,
    pub end: f64,
    pub syllables: Vec<Syllable>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub flag: Option<String>,
}

/// Line-weighted review score. The two confidence bands use observed
/// agreement with independent LRC starts (see docs/RELEASE-0.8.0.md).
/// Explicit failures contribute zero even when a timestamp happens to match.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quality {
    #[serde(skip)]
    credit: f64,
    pub quality_score: Option<f64>,
    pub poor_quality: Option<bool>,
    pub sung_lines: usize,
    pub flagged_lines: usize,
    pub mismatch_lines: usize,
    pub drift_lines: usize,
}

impl Quality {
    fn add(&mut self, flag: Option<&str>, confidence: impl Iterator<Item = f64>) {
        let (sum, n) = confidence.filter(|x| x.is_finite()).fold((0., 0usize), |(sum, n), v| (sum + v, n + 1));
        self.credit += match (flag, n) {
            (Some(_), _) => 0.,
            // Older files with no confidence retain the original flags-only score.
            (None, 0) => 100.,
            _ if sum / (n as f64) < 0.40 => 76.,
            _ => 86.,
        };
        self.sung_lines += 1;
        self.flagged_lines += usize::from(flag.is_some());
        self.mismatch_lines += usize::from(flag == Some("mismatch"));
        self.drift_lines += usize::from(flag == Some("drift"));
        let score = round3(self.credit / self.sung_lines as f64);
        self.quality_score = Some(score);
        self.poor_quality = Some(score < 80.);
    }

    pub fn measure(lines: &[Line]) -> Self {
        let mut total = Self::default();
        for line in lines.iter().filter(|line| !line.syllables.is_empty()) {
            total.add(line.flag.as_deref(), line.syllables.iter().map(|s| s.confidence));
        }
        total
    }
}

/// Compute from JSON so older StaffKit files with optional note and confidence
/// fields can be scored without loading the models or reconstructing the words.
/// Count each line once, by onset. Never allocate bins for instrumental gaps.
pub fn quality_fields(lines: &[Value]) -> Result<Map<String, Value>, String> {
    const WINDOW: u64 = 10;
    let mut total = Quality::default();
    let mut bins: BTreeMap<u64, (Quality, Vec<usize>)> = BTreeMap::new();
    for (i, line) in lines.iter().enumerate() {
        let points = line["syllables"].as_array().ok_or_else(|| format!("missing syllables on line {i}"))?;
        if points.is_empty() {
            continue;
        }
        let t = line["start"].as_f64().filter(|t| *t >= 0.0).ok_or_else(|| format!("invalid start on line {i}"))?;
        let flag = line["flag"].as_str();
        let confidence = points.iter().filter_map(|p| p["confidence"].as_f64());
        total.add(flag, confidence.clone());
        let (quality, flagged) = bins.entry(t as u64 / WINDOW * WINDOW).or_default();
        quality.add(flag, confidence);
        if flag.is_some() {
            flagged.push(i);
        }
    }
    let timeline = bins
        .into_iter()
        .map(|(start, (quality, flagged))| {
            let mut region = json!({"start": start, "end": start.saturating_add(WINDOW),
            "score": quality.quality_score, "lines": quality.sung_lines});
            if !flagged.is_empty() {
                region["flagged"] = json!(flagged);
                region["mismatch"] = json!(quality.mismatch_lines);
                region["drift"] = json!(quality.drift_lines);
            }
            region
        })
        .collect();
    let Value::Object(mut fields) = json!(total) else { unreachable!() };
    fields.insert("qualityVersion".into(), json!(2));
    fields.insert("qualityTimeline".into(), Value::Array(timeline));
    Ok(fields)
}

/// Vocal pitch contour in continuous MIDI semitones at `rate` frames per second (`None` for unvoiced frames).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pitch {
    pub rate: f64,
    pub frames: Vec<Option<f64>>,
}

/// Tempo, beat grid, and meter extracted from the isolated drums stem.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rhythm {
    pub bpm: f64,
    pub beats: Vec<f64>,
    #[serde(rename = "beatsPerBar")]
    pub beats_per_bar: u8,
}

struct Timed {
    length: usize,
    start: Option<f64>,
    end: Option<f64>,
    confidence: f64,
}

/// Splits a line into syllables (the default is `text::syllables`).
pub type Syllabify<'a> = &'a dyn Fn(&str) -> Vec<String>;

/// A timing file line from its aligned characters: each syllable starts at its first aligned character and ends
/// where the next starts (the last at its last character's end, so a held vowel keeps its length).
pub fn syllable_line(
    line: &str,
    chars: &[CharTime],
    line_time: Option<f64>,
    next_time: Option<f64>,
    syllables: Option<Syllabify>,
) -> Line {
    let body = text::scalars(line);
    if body.is_empty() || !body.chars().any(char::is_alphanumeric) {
        let start = line_time.unwrap_or(0.0).max(0.0);
        return Line {
            digest: String::new(),
            start,
            end: next_time.unwrap_or(start).max(start),
            syllables: vec![],
            flag: None,
        };
    }
    let pieces = match syllables {
        Some(f) => f(&body),
        None => text::syllables(&body),
    };
    let by_index: HashMap<usize, &CharTime> = chars.iter().map(|c| (c.index, c)).collect();
    let mut timed: Vec<Timed> = vec![];
    let mut at = 0;
    for piece in &pieces {
        let length = piece.chars().count();
        let hits: Vec<&&CharTime> = (at..at + length).filter_map(|i| by_index.get(&i)).collect();
        timed.push(Timed {
            length,
            start: hits.first().map(|h| h.start),
            end: hits.last().map(|h| h.end),
            confidence: if hits.is_empty() {
                0.0
            } else {
                round3(hits.iter().map(|h| h.score).sum::<f64>() / hits.len() as f64)
            },
        });
        at += length;
    }
    fill_gaps(&mut timed, line_time, next_time);
    for i in 0..timed.len().saturating_sub(1) {
        let following = timed[i + 1].start.unwrap();
        timed[i].end = Some(timed[i].start.unwrap().max(following));
    }
    let syllables: Vec<Syllable> = timed
        .iter()
        .map(|t| {
            let start = round3(t.start.unwrap());
            Syllable {
                length: t.length,
                start,
                end: round3(start.max(t.end.unwrap())),
                confidence: t.confidence,
                note: None,
                midi: None,
                original_midi: None,
                original_note: None,
            }
        })
        .collect();
    let mean = syllables.iter().map(|s| s.confidence).sum::<f64>() / syllables.len() as f64;
    let start = syllables[0].start;
    let flag = if mean < LOW_CONFIDENCE {
        Some("mismatch".to_string())
    } else if line_time.is_some_and(|t| (start - t).abs() > DRIFT_SECONDS) {
        Some("drift".to_string())
    } else {
        None
    };
    Line { digest: text::digest(&body), start, end: syllables.last().unwrap().end, syllables, flag }
}

/// AudienceKit's LyricTimingSyllables limit. Keep every NFC scalar when combining
/// highlights. Do this after scoring the line and before attaching melody notes.
const MAX_POINTS: usize = 120;

pub(crate) fn display_points(mut points: Vec<Syllable>) -> Vec<Syllable> {
    // A display cannot advance twice at the same instant. Keep the most
    // conservative confidence when there is a mixture of heard and inferred text.
    points.dedup_by(|later, earlier| {
        if later.start != earlier.start {
            return false;
        }
        earlier.length += later.length;
        earlier.end = later.end;
        earlier.confidence = earlier.confidence.min(later.confidence);
        true
    });
    let n = points.len();
    if n <= MAX_POINTS {
        return points;
    }
    // Evenly distribute the extra syllables across adjacent groups, retaining
    // real onsets and the last release instead of inventing a new time grid.
    (0..MAX_POINTS)
        .map(|i| {
            let group = &points[i * n / MAX_POINTS..(i + 1) * n / MAX_POINTS];
            let mut point = group[0].clone();
            point.end = group.last().unwrap().end;
            point.length = group.iter().map(|p| p.length).sum();
            point.confidence = group.iter().map(|p| p.confidence).fold(1.0, f64::min);
            point
        })
        .collect()
}

/// Syllables with no aligned character (digits, symbols the model can't spell) get times between their neighbours.
fn fill_gaps(timed: &mut [Timed], line_time: Option<f64>, next_time: Option<f64>) {
    let known: Vec<usize> = (0..timed.len()).filter(|&i| timed[i].start.is_some()).collect();
    if known.is_empty() {
        let start = line_time.unwrap_or(0.0).max(0.0);
        let end = next_time.unwrap_or(start + 0.4 * timed.len() as f64).max(start);
        let step = (end - start) / timed.len().max(1) as f64;
        for (i, s) in timed.iter_mut().enumerate() {
            s.start = Some(start + i as f64 * step);
            s.end = Some(start + (i + 1) as f64 * step);
        }
        return;
    }
    for i in 0..timed.len() {
        if timed[i].start.is_some() {
            continue;
        }
        let before = known.iter().rev().find(|&&k| k < i).copied();
        let after = known.iter().find(|&&k| k > i).copied();
        let lo = match (before, line_time) {
            (Some(b), _) => timed[b].end.unwrap(),
            (None, Some(t)) => after.map_or(t, |a| t.min(timed[a].start.unwrap())),
            (None, None) => timed[after.unwrap()].start.unwrap() - 0.3,
        }
        .max(0.0);
        let hi = after.map_or(lo + 0.3, |a| timed[a].start.unwrap().max(0.0));
        let lo = lo.min(hi);
        timed[i].start = Some(lo);
        timed[i].end = Some(lo.max(hi));
    }
}

/// The current time as Python's `datetime.now(timezone.utc).replace(microsecond=0).isoformat()`.
pub fn now_iso() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    iso_utc(secs as i64)
}

pub fn iso_utc(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}+00:00", rem / 3600, rem / 60 % 60, rem % 60)
}

pub fn document<S: AsRef<str>>(
    recording: &Recording,
    works: &[WorkLink],
    lyric_lines: &[S],
    lines: &[Line],
    model: &str,
) -> Value {
    document_with_extras(recording, works, lyric_lines, lines, None, None, model)
}

pub fn document_with_pitch<S: AsRef<str>>(
    recording: &Recording,
    works: &[WorkLink],
    lyric_lines: &[S],
    lines: &[Line],
    pitch: Option<&Pitch>,
    model: &str,
) -> Value {
    document_with_extras(recording, works, lyric_lines, lines, pitch, None, model)
}

pub fn document_with_melody<S: AsRef<str>>(
    recording: &Recording,
    works: &[WorkLink],
    lyric_lines: &[S],
    lines: &[Line],
    model: &str,
    melody: Option<&MelodyKey>,
) -> Value {
    document_with_extras(recording, works, lyric_lines, lines, None, melody, model)
}

pub fn document_with_extras<S: AsRef<str>>(
    recording: &Recording,
    works: &[WorkLink],
    lyric_lines: &[S],
    lines: &[Line],
    pitch: Option<&Pitch>,
    melody: Option<&MelodyKey>,
    model: &str,
) -> Value {
    document_with_stems(recording, works, lyric_lines, lines, pitch, melody, None, None, model)
}

/// [`document_with_extras`] plus the bassline contour and the drums' rhythm, when there are any.
#[allow(clippy::too_many_arguments)]
pub fn document_with_stems<S: AsRef<str>>(
    recording: &Recording,
    works: &[WorkLink],
    lyric_lines: &[S],
    lines: &[Line],
    pitch: Option<&Pitch>,
    melody: Option<&MelodyKey>,
    bass: Option<&Pitch>,
    rhythm: Option<&Rhythm>,
    model: &str,
) -> Value {
    let mut out = Map::new();
    out.insert("format".into(), json!(FORMAT));
    out.insert("recording".into(), recording.to_json());
    out.insert("works".into(), Value::Array(works.iter().map(WorkLink::to_json).collect()));
    out.insert("lyricVersion".into(), json!(text::lyric_version(lyric_lines)));
    out.insert("model".into(), json!(model));
    out.insert("createdAt".into(), json!(now_iso()));
    if let Some(m) = melody {
        out.insert("melody".into(), serde_json::to_value(m).unwrap());
    }
    let encoded: Vec<Value> = lines.iter().map(|line| json!(line)).collect();
    if let Ok(fields) = quality_fields(&encoded) {
        out.extend(fields);
    }
    out.insert("lines".into(), Value::Array(encoded));
    if let Some(pitch) = pitch {
        out.insert("pitch".into(), serde_json::to_value(pitch).unwrap());
    }
    if let Some(bass) = bass {
        out.insert("bass".into(), serde_json::to_value(bass).unwrap());
    }
    if let Some(rhythm) = rhythm {
        out.insert("rhythm".into(), serde_json::to_value(rhythm).unwrap());
    }
    let mut document = Value::Object(out);
    trim_silence(&mut document);
    document
}

/// StaffKit returns nil past the last frame. Only trailing nulls are redundant:
/// leading and interior silence locate subsequent notes on the sample grid.
pub(crate) fn trim_silence(document: &mut Value) {
    for key in ["pitch", "bass"] {
        if let Some(frames) = document.get_mut(key).and_then(|p| p.get_mut("frames")).and_then(Value::as_array_mut) {
            while frames.last().is_some_and(Value::is_null) {
                frames.pop();
            }
        }
    }
}

/// JSON as Python's `json.dumps(..., ensure_ascii=False, indent=1)` writes it.
pub fn to_json_text(value: &Value) -> String {
    let mut out = Vec::new();
    let formatter = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, formatter);
    value.serialize(&mut serializer).unwrap();
    String::from_utf8(out).unwrap()
}

pub fn cache_key<S: AsRef<str>>(recording: &Recording, lyric_lines: &[S], model: &str) -> String {
    format!("{}|{}|{}", recording.key(), text::lyric_version(lyric_lines), model)
}

/// The file the timing is cached as, as StaffKit's `SyllableTiming.fileName`.
pub fn file_name<S: AsRef<str>>(recording: &Recording, lyric_lines: &[S], model: &str) -> String {
    format!("{}.json", text::sha(&cache_key(recording, lyric_lines, model), 24))
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn clock(seconds: f64) -> String {
    // Python's round(): half to even on the exact value.
    let ms = (seconds.max(0.0) * 1000.0).round_ties_even() as i64;
    format!("{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60000 % 60, ms / 1000 % 60, ms % 1000)
}

/// The timing with its words as TTML (StaffKit's `SyllableTTML.document`), only for words the venue may keep.
pub fn ttml<S: AsRef<str>>(lyric_lines: &[S], lines: &[Line], title: Option<&str>, artist: Option<&str>) -> String {
    let mut by_digest: HashMap<String, Vec<String>> = HashMap::new();
    for line in lyric_lines {
        let body = text::scalars(line.as_ref());
        if !body.is_empty() {
            by_digest.entry(text::digest(&body)).or_default().push(body);
        }
    }
    for v in by_digest.values_mut() {
        v.reverse();
    }
    let mut out = vec![
        r#"<?xml version="1.0" encoding="UTF-8"?>"#.to_string(),
        concat!(
            r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" "#,
            r#"xmlns:itunes="http://music.apple.com/lyric-ttml-internal" itunes:timing="Word" xml:lang="en">"#
        )
        .to_string(),
        format!(
            "<head><metadata>{}{}</metadata></head>",
            title
                .filter(|t| !t.is_empty())
                .map(|t| format!("<ttm:title>{}</ttm:title>", escape(t)))
                .unwrap_or_default(),
            artist
                .filter(|a| !a.is_empty())
                .map(|a| format!(r#"<ttm:agent type="person"><ttm:name>{}</ttm:name></ttm:agent>"#, escape(a)))
                .unwrap_or_default()
        ),
    ];
    let end = lines.last().map_or(0.0, |l| l.end);
    out.push(format!(r#"<body dur="{}">"#, clock(end)));
    out.push(format!(r#"<div begin="{}" end="{}">"#, clock(lines.first().map_or(0.0, |l| l.start)), clock(end)));
    for line in lines {
        if line.syllables.is_empty() {
            continue;
        }
        let Some(body) = by_digest.get_mut(&line.digest).and_then(Vec::pop) else { continue };
        let body: Vec<char> = body.chars().collect();
        if line.syllables.iter().map(|s| s.length).sum::<usize>() != body.len() {
            continue;
        }
        let mut spans = String::new();
        let mut at = 0;
        for s in &line.syllables {
            let piece: String = body[at..at + s.length].iter().collect();
            at += s.length;
            let word = piece.trim_end();
            spans.push_str(&format!(
                r#"<span begin="{}" end="{}">{}</span>"#,
                clock(s.start),
                clock(s.end),
                escape(word)
            ));
            if word != piece {
                spans.push(' ');
            }
        }
        out.push(format!(r#"<p begin="{}" end="{}">{spans}</p>"#, clock(line.start), clock(line.end)));
    }
    out.extend(["</div>".into(), "</body>".into(), "</tt>".into(), String::new()]);
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_dates() {
        assert_eq!(iso_utc(0), "1970-01-01T00:00:00+00:00");
        assert_eq!(iso_utc(1_796_083_200), "2026-12-01T00:00:00+00:00");
    }

    #[test]
    fn python_rounding() {
        assert_eq!(round3(1.0005), 1.0);
        assert_eq!(round3(0.12345), 0.123);
        assert_eq!(clock(1.3), "00:00:01.300");
    }

    #[test]
    fn fill_gaps_keeps_syllables_non_negative_and_monotonic() {
        // Untimed line starting with an unspellable token ("1, ") before 0.3s: clamped to 0.0, not -0.2.
        let go_early = [
            CharTime { index: 3, start: 0.1, end: 0.15, score: 0.9 },
            CharTime { index: 4, start: 0.15, end: 0.25, score: 0.9 },
        ];
        let untimed = syllable_line("1, go", &go_early, None, None, None);
        assert_eq!(untimed.syllables.len(), 2);
        assert_eq!(untimed.syllables[0].start, 0.0);
        assert_eq!(untimed.syllables[0].end, 0.1);
        assert_eq!(untimed.syllables[1].start, 0.1);
        assert!(untimed.syllables.windows(2).all(|w| w[0].start <= w[1].start && w[0].end <= w[1].end));

        // Timed line at 2.0s whose first aligned word landed early inside SLACK_SECONDS at 1.2s: lo <= hi.
        let go_slack = [
            CharTime { index: 3, start: 1.2, end: 1.3, score: 0.9 },
            CharTime { index: 4, start: 1.3, end: 1.4, score: 0.9 },
        ];
        let slack = syllable_line("1, go", &go_slack, Some(2.0), Some(4.0), None);
        assert_eq!(slack.syllables[0].start, 1.2);
        assert_eq!(slack.syllables[0].end, 1.2);
        assert_eq!(slack.syllables[1].start, 1.2);
        assert_eq!(slack.syllables[1].end, 1.4);
        assert!(slack.syllables.windows(2).all(|w| w[0].start <= w[1].start));

        // Normal timed line at 1.0s with aligned word at 1.5s keeps line_time on leading unspellable syllable.
        let go_normal = [
            CharTime { index: 3, start: 1.5, end: 1.6, score: 0.9 },
            CharTime { index: 4, start: 1.6, end: 1.7, score: 0.9 },
        ];
        let normal = syllable_line("1, go", &go_normal, Some(1.0), Some(3.0), None);
        assert_eq!(normal.syllables[0].start, 1.0);
        assert_eq!(normal.syllables[0].end, 1.5);
        assert_eq!(normal.syllables[1].start, 1.5);

        // Trailing unspellable syllable extends 0.3s after the preceding aligned syllable.
        let go_lead = [
            CharTime { index: 0, start: 1.0, end: 1.1, score: 0.9 },
            CharTime { index: 1, start: 1.1, end: 1.2, score: 0.9 },
        ];
        let trailing = syllable_line("go 1", &go_lead, None, None, None);
        assert_eq!(trailing.syllables[0].start, 1.0);
        assert_eq!(trailing.syllables[0].end, 1.2);
        assert_eq!(trailing.syllables[1].start, 1.2);
        assert_eq!(trailing.syllables[1].end, 1.5);
    }
}
