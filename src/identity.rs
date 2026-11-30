//! Who the recording is: identifiers from the file's tags (what MusicBrainz Picard and the stores write), the
//! Chromaprint fingerprint (`fpcalc`, run locally, free), and, when the venue runs one, a local MusicBrainz mirror
//! (CC0 dumps plus the replication feed) for the recording's works. The AcoustID web service is free only for
//! non-commercial use, so it isn't called.

use std::path::Path;
use std::process::Command;

use lofty::file::{AudioFile, TaggedFileExt};
use lofty::tag::{Accessor, ItemKey};
use serde_json::Value;

use crate::timing::{Recording, WorkLink};

/// Fills what the command line left out from the file's tags: title, artist, album, ISRC, MusicBrainz recording ID,
/// barcode, and the duration.
pub fn read_tags(path: &Path, recording: &mut Recording) {
    let Ok(file) = lofty::read_from_path(path) else { return };
    if recording.duration.is_none() {
        let length = file.properties().duration().as_secs_f64();
        if length > 0.0 {
            recording.duration = Some(crate::timing::round3(length));
        }
    }
    let Some(tag) = file.primary_tag().or_else(|| file.first_tag()) else { return };
    let text = |key: ItemKey| tag.get_string(key).map(str::trim).filter(|v| !v.is_empty()).map(String::from);
    let empty = |v: &Option<String>| v.as_deref().is_none_or(str::is_empty);
    if recording.title.is_empty() {
        recording.title = tag.title().map(|t| t.trim().to_string()).unwrap_or_default();
    }
    if empty(&recording.artist) {
        recording.artist = tag.artist().map(|a| a.trim().to_string()).filter(|a| !a.is_empty());
    }
    if empty(&recording.album) {
        recording.album = tag.album().map(|a| a.trim().to_string()).filter(|a| !a.is_empty());
    }
    if empty(&recording.isrc) {
        recording.isrc = text(ItemKey::Isrc);
    }
    if empty(&recording.musicbrainz_recording_id) {
        recording.musicbrainz_recording_id = text(ItemKey::MusicBrainzRecordingId);
    }
    if empty(&recording.barcode) {
        recording.barcode = text(ItemKey::Barcode);
    }
}

fn which(program: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|p| p.join(program).is_file()))
        .unwrap_or(false)
}

/// Chromaprint's compressed fingerprint of the first two minutes and the duration, from `fpcalc`; (None, None)
/// without it (`brew install chromaprint`).
pub fn fingerprint(path: &Path) -> (Option<String>, Option<f64>) {
    if !which("fpcalc") {
        return (None, None);
    }
    let Ok(out) = Command::new("fpcalc").arg("-json").arg(path).output() else { return (None, None) };
    if !out.status.success() {
        return (None, None);
    }
    let Ok(data) = serde_json::from_slice::<Value>(&out.stdout) else { return (None, None) };
    (data.get("fingerprint").and_then(Value::as_str).map(String::from), data.get("duration").and_then(Value::as_f64))
}

/// Chromaprint's raw sub-fingerprints for the whole file (about eight a second), for a film's timeline.
pub fn fingerprint_timeline(path: &Path) -> Option<Vec<u32>> {
    if !which("fpcalc") {
        return None;
    }
    let out = Command::new("fpcalc").args(["-raw", "-length", "0", "-json"]).arg(path).output().ok()?;
    let data: Value = serde_json::from_slice(&out.stdout).ok()?;
    Some(data.get("fingerprint")?.as_array()?.iter().filter_map(|v| v.as_i64().map(|v| v as u32)).collect())
}

/// How alike two raw fingerprints are, 0 to 1 (1 is identical bits), at their best alignment within `max_shift`
/// sub-fingerprints: the same recording from another source scores well over 0.65.
pub fn similarity(a: &[u32], b: &[u32], max_shift: i64) -> f64 {
    let mut best = 0.0f64;
    for shift in -max_shift..=max_shift {
        let (a0, b0) = (shift.max(0) as usize, (-shift).max(0) as usize);
        if a0 >= a.len() || b0 >= b.len() {
            continue;
        }
        let pairs: Vec<(u32, u32)> = a[a0..].iter().copied().zip(b[b0..].iter().copied()).collect();
        if pairs.len() < 8 {
            continue;
        }
        let differing: u32 = pairs.iter().map(|(x, y)| (x ^ y).count_ones()).sum();
        best = best.max(1.0 - differing as f64 / (32.0 * pairs.len() as f64));
    }
    best
}

/// MusicBrainz's "recording of" rows (work MBID, name, ISWC, link attribute) as work links: its medley and cover
/// attributes become those kinds, live a variant. MusicBrainz has no time ranges, so medley ranges come from the
/// command line.
pub fn works_from_rows(rows: &[(String, String, Option<String>, Option<String>)]) -> Vec<WorkLink> {
    let mut order: Vec<String> = vec![];
    let mut works: std::collections::HashMap<String, (String, Option<String>, Vec<String>)> = Default::default();
    for (gid, name, iswc, attribute) in rows {
        let work = works.entry(gid.clone()).or_insert_with(|| {
            order.push(gid.clone());
            (name.clone(), iswc.clone(), vec![])
        });
        if iswc.is_some() && work.1.is_none() {
            work.1 = iswc.clone();
        }
        if let Some(a) = attribute {
            work.2.push(a.to_lowercase());
        }
    }
    order
        .iter()
        .map(|gid| {
            let (name, iswc, attributes) = &works[gid];
            let mut link = WorkLink::new(name.clone(), crate::musicbrainz::kind_from(attributes));
            link.iswc = iswc.clone();
            link.musicbrainz_work_id = Some(gid.clone());
            link
        })
        .collect()
}

#[cfg(feature = "mirror")]
const RECORDING_BY_ISRC: &str = "SELECT r.gid::text FROM musicbrainz.isrc i JOIN musicbrainz.recording r ON r.id = \
    i.recording WHERE i.isrc = $1 ORDER BY r.id LIMIT 1";
#[cfg(feature = "mirror")]
const WORKS: &str = "SELECT w.gid::text, w.name, iswc.iswc, lat.name FROM musicbrainz.recording r \
    JOIN musicbrainz.l_recording_work lrw ON lrw.entity0 = r.id JOIN musicbrainz.work w ON w.id = lrw.entity1 \
    LEFT JOIN musicbrainz.iswc iswc ON iswc.work = w.id LEFT JOIN musicbrainz.link_attribute la ON la.link = lrw.link \
    LEFT JOIN musicbrainz.link_attribute_type lat ON lat.id = la.attribute_type WHERE r.gid = $1::uuid \
    ORDER BY lrw.link_order, w.id";

/// The recording's MBID (by ISRC) and works from a local MusicBrainz mirror (the `mirror` feature).
#[cfg(feature = "mirror")]
pub fn musicbrainz_lookup(dsn: &str, recording: &mut Recording) -> Result<Vec<WorkLink>, String> {
    let mut client = postgres::Client::connect(dsn, postgres::NoTls).map_err(|e| e.to_string())?;
    if recording.musicbrainz_recording_id.is_none()
        && let Some(isrc) = &recording.isrc
    {
        let rows = client.query(RECORDING_BY_ISRC, &[&crate::timing::isrc_code(isrc)]).map_err(|e| e.to_string())?;
        if let Some(row) = rows.first() {
            recording.musicbrainz_recording_id = Some(row.get::<_, String>(0));
        }
    }
    let Some(mbid) = recording.musicbrainz_recording_id.clone() else { return Ok(vec![]) };
    let rows = client.query(WORKS, &[&mbid]).map_err(|e| e.to_string())?;
    let rows: Vec<_> = rows.iter().map(|r| (r.get(0), r.get(1), r.get(2), r.get(3))).collect();
    Ok(works_from_rows(&rows))
}

#[cfg(not(feature = "mirror"))]
pub fn musicbrainz_lookup(_dsn: &str, _recording: &mut Recording) -> Result<Vec<WorkLink>, String> {
    Err("this build has no MusicBrainz mirror support (build with --features mirror)".into())
}
