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

fn find_in_path(program: &str, path_env: Option<&std::ffi::OsStr>) -> Option<std::path::PathBuf> {
    let paths = path_env?;
    std::env::split_paths(paths).map(|p| p.join(program)).find(|p| p.is_file())
}

fn fingerprint_in(path: &Path, path_env: Option<&std::ffi::OsStr>) -> (Option<String>, Option<f64>) {
    let Some(fpcalc) = find_in_path("fpcalc", path_env) else { return (None, None) };
    let Ok(out) = Command::new(fpcalc).arg("-json").arg(path).output() else { return (None, None) };
    if !out.status.success() {
        return (None, None);
    }
    let Ok(data) = serde_json::from_slice::<Value>(&out.stdout) else { return (None, None) };
    (data.get("fingerprint").and_then(Value::as_str).map(String::from), data.get("duration").and_then(Value::as_f64))
}

/// Chromaprint's compressed fingerprint of the first two minutes and the duration, from `fpcalc`; (None, None)
/// without it (`brew install chromaprint`).
pub fn fingerprint(path: &Path) -> (Option<String>, Option<f64>) {
    fingerprint_in(path, std::env::var_os("PATH").as_deref())
}

fn fingerprint_timeline_in(path: &Path, path_env: Option<&std::ffi::OsStr>) -> Option<Vec<u32>> {
    let fpcalc = find_in_path("fpcalc", path_env)?;
    let out = Command::new(fpcalc).args(["-raw", "-length", "0", "-json"]).arg(path).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let data: Value = serde_json::from_slice(&out.stdout).ok()?;
    Some(data.get("fingerprint")?.as_array()?.iter().filter_map(|v| v.as_i64().map(|v| v as u32)).collect())
}

/// Chromaprint's raw sub-fingerprints for the whole file (about eight a second), for a film's timeline.
pub fn fingerprint_timeline(path: &Path) -> Option<Vec<u32>> {
    fingerprint_timeline_in(path, std::env::var_os("PATH").as_deref())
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

#[cfg(test)]
mod tests {
    use lofty::config::WriteOptions;
    use lofty::tag::{Tag, TagExt, TagType};

    use super::*;

    fn write_wav(path: &Path, rate: u32, samples: usize) {
        let data_len = (samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.resize(44 + data_len as usize, 0);
        std::fs::write(path, wav).unwrap();
    }

    #[test]
    fn read_tags_fills_empty_fields_and_preserves_given_ones() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("tagged.wav");
        write_wav(&wav, 8000, 8000);

        let mut tag = Tag::new(TagType::Id3v2);
        tag.set_title("  Tagged Title  ".into());
        tag.set_artist("  Tagged Artist ".into());
        tag.set_album("  Tagged Album ".into());
        tag.insert_text(ItemKey::Isrc, "USABC2600099".into());
        tag.insert_text(ItemKey::MusicBrainzRecordingId, "5b11f4ce-a62d-471e-81fc-a69a8278c7da".into());
        tag.insert_text(ItemKey::Barcode, "012345678905".into());
        tag.save_to_path(&wav, WriteOptions::default()).unwrap();

        let mut empty = Recording::default();
        read_tags(&wav, &mut empty);
        assert_eq!(empty.title, "Tagged Title");
        assert_eq!(empty.artist.as_deref(), Some("Tagged Artist"));
        assert_eq!(empty.album.as_deref(), Some("Tagged Album"));
        assert_eq!(empty.isrc.as_deref(), Some("USABC2600099"));
        assert_eq!(empty.musicbrainz_recording_id.as_deref(), Some("5b11f4ce-a62d-471e-81fc-a69a8278c7da"));
        assert_eq!(empty.barcode.as_deref(), Some("012345678905"));
        assert_eq!(empty.duration, Some(1.0));

        let mut given = Recording {
            title: "CLI Title".into(),
            artist: Some("CLI Artist".into()),
            album: Some("CLI Album".into()),
            isrc: Some("GBXYZ9900001".into()),
            musicbrainz_recording_id: Some("11111111-2222-3333-4444-555555555555".into()),
            barcode: Some("999999999999".into()),
            duration: Some(42.5),
            ..Default::default()
        };
        read_tags(&wav, &mut given);
        assert_eq!(given.title, "CLI Title");
        assert_eq!(given.artist.as_deref(), Some("CLI Artist"));
        assert_eq!(given.album.as_deref(), Some("CLI Album"));
        assert_eq!(given.isrc.as_deref(), Some("GBXYZ9900001"));
        assert_eq!(given.musicbrainz_recording_id.as_deref(), Some("11111111-2222-3333-4444-555555555555"));
        assert_eq!(given.barcode.as_deref(), Some("999999999999"));
        assert_eq!(given.duration, Some(42.5));

        let mut untouched = Recording::default();
        read_tags(&dir.path().join("missing.wav"), &mut untouched);
        assert_eq!(untouched, Recording::default());
    }

    #[cfg(unix)]
    #[test]
    fn fingerprint_handles_missing_and_mock_fpcalc() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let audio = dir.path().join("song.wav");
        std::fs::write(&audio, b"").unwrap();

        let empty_bin = dir.path().join("empty_bin");
        std::fs::create_dir(&empty_bin).unwrap();
        assert_eq!(fingerprint_in(&audio, None), (None, None));
        assert_eq!(fingerprint_in(&audio, Some(empty_bin.as_os_str())), (None, None));
        assert_eq!(fingerprint_timeline_in(&audio, Some(empty_bin.as_os_str())), None);

        let bin_dir = dir.path().join("bin");
        std::fs::create_dir(&bin_dir).unwrap();
        let script = bin_dir.join("fpcalc");
        std::fs::write(
            &script,
            "#!/bin/sh\nif [ \"$1\" = \"-raw\" ]; then\n  printf '{\"fingerprint\": [100, -1, 42], \"duration\": 184.5}\\n'\nelse\n  printf '{\"fingerprint\": \"AQAAtest\", \"duration\": 184.5}\\n'\nfi\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        assert_eq!(fingerprint_in(&audio, Some(bin_dir.as_os_str())), (Some("AQAAtest".into()), Some(184.5)));
        assert_eq!(fingerprint_timeline_in(&audio, Some(bin_dir.as_os_str())), Some(vec![100, u32::MAX, 42]));

        let fail_dir = dir.path().join("fail_bin");
        std::fs::create_dir(&fail_dir).unwrap();
        let fail_script = fail_dir.join("fpcalc");
        std::fs::write(&fail_script, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&fail_script, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(fingerprint_in(&audio, Some(fail_dir.as_os_str())), (None, None));
        assert_eq!(fingerprint_timeline_in(&audio, Some(fail_dir.as_os_str())), None);
    }

    #[test]
    fn similarity_works_from_rows_and_mirror_lookup_edge_cases() {
        // Fewer than 8 overlapping frames always score 0.0.
        assert_eq!(similarity(&[0xaaaa_aaaa; 7], &[0xaaaa_aaaa; 7], 5), 0.0);
        let exact = [0x1234_5678u32; 12];
        assert_eq!(similarity(&exact, &exact, 0), 1.0);
        assert_eq!(similarity(&exact, &[!0x1234_5678u32; 12], 0), 0.0);
        assert!((similarity(&exact, &[0x1234_5678u32 ^ 0xffff; 12], 0) - 0.5).abs() < 1e-9);

        let mut shifted = vec![0u32; 4];
        shifted.extend_from_slice(&exact);
        assert_eq!(similarity(&exact, &shifted, 4), 1.0);
        assert!(similarity(&exact, &shifted, 2) < 1.0);

        assert!(works_from_rows(&[]).is_empty());
        let rows = [
            ("g1".into(), "One".into(), None, Some("Cover".into())),
            ("g1".into(), "One".into(), Some("T-100".into()), Some("Medley".into())),
            ("g2".into(), "Two".into(), None, Some("Live".into())),
        ];
        let links = works_from_rows(&rows);
        assert_eq!(links.len(), 2);
        assert_eq!((links[0].kind.as_str(), links[0].iswc.as_deref()), ("medley", Some("T-100")));
        assert_eq!(links[1].kind, "variant");

        let mut rec = Recording::titled("Song");
        assert!(musicbrainz_lookup("host=127.0.0.1 port=1 user=postgres connect_timeout=1", &mut rec).is_err());
    }
}
