//! Velvet Display's "Time These Songs": velvet-align running in the background on the venue's Mac, timing the
//! folders Velvet Display hands it. The app is sandboxed, so it can't start the aligner itself; instead it leaves a
//! job in its `Timing Jobs` folder and this agent (installed once with `velvet-align --install-agent`, a launchd agent
//! that starts at login) picks it up.
//!
//! - `<id>.json`: a job from Velvet Display, `{"id", "folder", "playlist"?, "force"?, "at"}`.
//! - `<id>.status.json`: the agent's progress on it, `{"id", "folder", "state": "waiting|running|done|failed",
//!   "total", "number", "song", "counts": {outcome: n}, "updated"}`, rewritten as each song starts and ends.
//! - `agent.json`: the agent's heartbeat, `{"version", "pid", "at", "busy"}`, so Velvet Display shows whether it runs.
//! - `folders.json`: every folder it has timed. When a song is marked as badly timed (Timing/Redo), those folders are
//!   gone through again, so the song is found and timed the other way; everything already timed is skipped.
//!
//! A job's folder is any folder on the Mac: the agent runs as the venue's user, outside the sandbox.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::library::unix_now;
use crate::redo;
use crate::run::Progress;
use crate::timing::to_json_text;

pub const LABEL: &str = "com.audiencekit.velvet-align";
pub const REDO_JOB: &str = "redo";

/// Runs one folder (the batch, with the models loaded once): the folder, the playlist, force, and the progress hook.
pub type RunFolder<'a> = &'a mut dyn FnMut(&Path, Option<&Path>, bool, Option<Progress<'_>>) -> Result<i32, String>;

fn write(path: &Path, data: &Value) -> std::io::Result<()> {
    let temporary = path.with_extension("tmp");
    std::fs::write(&temporary, to_json_text(data))?;
    std::fs::rename(temporary, path)
}

fn read(path: &Path) -> Option<Map<String, Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str(&text).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

pub fn heartbeat(jobs: &Path, busy: Option<&str>) {
    let _ = write(
        &jobs.join("agent.json"),
        &json!({"version": crate::VERSION, "pid": std::process::id(), "at": unix_now(), "busy": busy}),
    );
}

/// Jobs not started yet, oldest first.
pub fn pending(jobs: &Path) -> Vec<Map<String, Value>> {
    let Ok(entries) = std::fs::read_dir(jobs) else { return vec![] };
    let mut paths: Vec<(std::time::SystemTime, PathBuf)> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter_map(|p| Some((p.metadata().ok()?.modified().ok()?, p)))
        .collect();
    paths.sort();
    let mut found = vec![];
    for (_, path) in paths {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if name == "agent.json" || name == "folders.json" || name.ends_with(".status.json") {
            continue;
        }
        let Some(mut job) = read(&path) else { continue };
        if !job.get("folder").and_then(Value::as_str).is_some_and(|f| !f.is_empty()) {
            continue;
        }
        let stem = name.trim_end_matches(".json").to_string();
        let id = job.entry("id").or_insert(json!(stem)).as_str().map(String::from).unwrap_or(stem);
        let status = read(&jobs.join(format!("{id}.status.json")));
        if status
            .and_then(|s| s.get("state").and_then(Value::as_str).map(String::from))
            .is_some_and(|s| ["running", "done", "failed"].contains(&s.as_str()))
        {
            continue;
        }
        found.push(job);
    }
    found
}

pub fn folders(jobs: &Path) -> Vec<String> {
    read(&jobs.join("folders.json"))
        .and_then(|d| d.get("folders").and_then(Value::as_array).cloned())
        .map(|a| a.iter().filter_map(|f| f.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

pub fn remember(jobs: &Path, folder: &str) {
    let mut known = folders(jobs);
    if !known.iter().any(|f| f == folder) {
        known.push(folder.into());
        let _ = write(&jobs.join("folders.json"), &json!({"folders": known}));
    }
}

fn expand(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => dirs::home_dir().unwrap_or_default().join(rest),
        None => PathBuf::from(path),
    }
}

/// Times one job's folder, keeping its status file up to date; its final state.
pub fn run_job(jobs: &Path, job: &Map<String, Value>, run_folder: RunFolder) -> &'static str {
    let id = job.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
    let folder_text = job.get("folder").and_then(Value::as_str).unwrap_or_default().to_string();
    let status_path = jobs.join(format!("{id}.status.json"));
    let mut status = json!({"id": id, "folder": folder_text, "state": "running", "total": 0, "number": 0,
                            "song": null, "counts": {}, "updated": unix_now()});
    let _ = write(&status_path, &status);
    heartbeat(jobs, Some(&id));

    let fail = |status: &mut Value, error: String| -> &'static str {
        status["state"] = json!("failed");
        status["error"] = json!(error);
        status["updated"] = json!(unix_now());
        let _ = write(&status_path, status);
        "failed"
    };
    let folder = expand(&folder_text);
    if !folder.is_dir() {
        return fail(&mut status, format!("No folder at {}", folder.display()));
    }
    let playlist = job.get("playlist").and_then(Value::as_str).filter(|p| !p.is_empty()).map(expand);
    let force = job.get("force").is_some_and(|f| f.as_bool().unwrap_or(false) || f.as_i64().is_some_and(|n| n != 0));
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let result = {
        let status_ref = &mut status;
        let mut progress = |number: usize, total: usize, song: &str, outcome: Option<&str>| {
            if let Some(outcome) = outcome {
                *counts.entry(outcome.into()).or_default() += 1;
            }
            status_ref["total"] = json!(total);
            status_ref["number"] = json!(number);
            status_ref["song"] = if outcome.is_none() { json!(song) } else { Value::Null };
            status_ref["counts"] = json!(counts);
            status_ref["updated"] = json!(unix_now());
            let _ = write(&status_path, status_ref);
            heartbeat(jobs, Some(&id));
        };
        run_folder(&folder, playlist.as_deref(), force, Some(&mut progress))
    };
    let code = match result {
        Ok(code) => code,
        // The agent keeps running for the next job.
        Err(error) => return fail(&mut status, error),
    };
    if id != REDO_JOB {
        remember(jobs, &folder.to_string_lossy());
    }
    let state = if code == 0 || code == 1 { "done" } else { "failed" };
    status["state"] = json!(state);
    status["song"] = Value::Null;
    status["updated"] = json!(unix_now());
    let _ = write(&status_path, &status);
    state
}

/// One look: the next job, else the folders again when a song is waiting to be timed again. Whether it did any.
pub fn tick(jobs: &Path, out: &Path, run_folder: RunFolder) -> std::io::Result<bool> {
    std::fs::create_dir_all(jobs)?;
    heartbeat(jobs, None);
    let waiting = pending(jobs);
    if let Some(job) = waiting.first() {
        run_job(jobs, job, run_folder);
        return Ok(true);
    }
    if !redo::requests(out).is_empty() {
        for folder in folders(jobs) {
            // The redo job's status is replaced each pass; the requests are cleared as each song is timed again.
            let _ = std::fs::remove_file(jobs.join(format!("{REDO_JOB}.status.json")));
            let mut job = Map::new();
            job.insert("id".into(), json!(REDO_JOB));
            job.insert("folder".into(), json!(folder));
            run_job(jobs, &job, run_folder);
            if redo::requests(out).is_empty() {
                break;
            }
        }
        return Ok(true);
    }
    Ok(false)
}

pub fn watch(jobs: &Path, out: &Path, run_folder: RunFolder, interval: Duration) -> ! {
    eprintln!("velvet-align {} watching {}", crate::VERSION, jobs.display());
    loop {
        let worked = tick(jobs, out, run_folder).unwrap_or_else(|error| {
            eprintln!("Couldn't read the jobs: {error}");
            false
        });
        if !worked {
            std::thread::sleep(interval);
        }
    }
}

// launchd

pub fn plist_path() -> PathBuf {
    dirs::home_dir().unwrap_or_default().join("Library/LaunchAgents").join(format!("{LABEL}.plist"))
}

/// The launch agent: this program with `--watch` (and the settings it was installed with).
pub fn agent_plist(program: &Path, extra: &[String]) -> plist::Value {
    let logs = dirs::home_dir().unwrap_or_default().join("Library/Logs/velvet-align.log");
    let logs = plist::Value::String(logs.to_string_lossy().into_owned());
    let mut arguments = vec![plist::Value::String(program.to_string_lossy().into_owned()), "--watch".into()];
    arguments.extend(extra.iter().map(|a| plist::Value::String(a.clone())));
    let mut dict = plist::Dictionary::new();
    dict.insert("Label".into(), LABEL.into());
    dict.insert("ProgramArguments".into(), plist::Value::Array(arguments));
    dict.insert("RunAtLoad".into(), true.into());
    dict.insert("KeepAlive".into(), true.into());
    dict.insert("ProcessType".into(), "Background".into());
    dict.insert("StandardOutPath".into(), logs.clone());
    dict.insert("StandardErrorPath".into(), logs);
    plist::Value::Dictionary(dict)
}

fn domain() -> String {
    // SAFETY: getuid has no preconditions and can't fail.
    unsafe extern "C" {
        fn getuid() -> u32;
    }
    format!("gui/{}", unsafe { getuid() })
}

fn launchctl(args: &[&str]) {
    let _ = std::process::Command::new("launchctl").args(args).status();
}

/// Writes the launch agent and starts it (again, if it was loaded), so it runs now and at every login.
pub fn install(extra: &[String]) -> Result<PathBuf, String> {
    let path = plist_path();
    let program = std::env::current_exe().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    agent_plist(&program, extra).to_file_xml(&path).map_err(|e| e.to_string())?;
    let (domain, file) = (domain(), path.to_string_lossy().into_owned());
    launchctl(&["bootout", &domain, &file]);
    launchctl(&["bootstrap", &domain, &file]);
    Ok(path)
}

pub fn uninstall() {
    let path = plist_path();
    launchctl(&["bootout", &domain(), &path.to_string_lossy()]);
    let _ = std::fs::remove_file(path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_job_runs_once_and_its_folder_is_remembered() {
        let dir = tempfile::tempdir().unwrap();
        let (jobs, out, music) = (dir.path().join("jobs"), dir.path().join("out"), dir.path().join("music"));
        std::fs::create_dir_all(&jobs).unwrap();
        std::fs::create_dir_all(&music).unwrap();
        std::fs::write(jobs.join("a.json"), json!({"folder": music.to_string_lossy()}).to_string()).unwrap();
        let mut runs = 0;
        let mut run = |folder: &Path, playlist: Option<&Path>, force: bool, progress: Option<Progress>| {
            assert!(folder.is_dir() && playlist.is_none() && !force);
            if let Some(p) = progress {
                p(1, 1, "Song", None);
                p(1, 1, "Song", Some("timed"));
            }
            runs += 1;
            Ok(0)
        };
        assert!(tick(&jobs, &out, &mut run).unwrap());
        assert!(!tick(&jobs, &out, &mut run).unwrap());
        assert_eq!(runs, 1);
        let status = read(&jobs.join("a.status.json")).unwrap();
        assert_eq!(status["state"], "done");
        assert_eq!(status["counts"]["timed"], 1);
        assert_eq!(folders(&jobs), [music.to_string_lossy().into_owned()]);
        assert!(read(&jobs.join("agent.json")).is_some());
    }

    #[test]
    fn a_missing_folder_fails_the_job() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("b.json"), r#"{"id": "b", "folder": "/no/such/folder"}"#).unwrap();
        let mut run =
            |_: &Path, _: Option<&Path>, _: bool, _: Option<Progress>| -> Result<i32, String> { unreachable!() };
        tick(dir.path(), &dir.path().join("out"), &mut run).unwrap();
        assert_eq!(read(&dir.path().join("b.status.json")).unwrap()["state"], "failed");
    }

    #[test]
    fn the_plist_runs_watch() {
        let value = agent_plist(Path::new("/usr/local/bin/velvet-align"), &["--models".into(), "/m".into()]);
        let args = value.as_dictionary().unwrap()["ProgramArguments"].as_array().unwrap();
        let args: Vec<&str> = args.iter().map(|a| a.as_string().unwrap()).collect();
        assert_eq!(args, ["/usr/local/bin/velvet-align", "--watch", "--models", "/m"]);
    }
}
