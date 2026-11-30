"""Velvet Display's "Time These Songs": velvet-align running in the background on the venue's Mac, timing the folders
Velvet Display hands it. The app is sandboxed, so it can't start the aligner itself; instead it leaves a job in its
``Timing Jobs`` folder and this agent (installed once with ``velvet-align --install-agent``, a launchd agent that
starts at login) picks it up.

- ``<id>.json``: a job from Velvet Display, ``{"id", "folder", "playlist"?, "force"?, "at"}``.
- ``<id>.status.json``: the agent's progress on it, ``{"id", "folder", "state": "waiting|running|done|failed",
  "total", "number", "song", "counts": {outcome: n}, "updated"}``, rewritten as each song starts and ends.
- ``agent.json``: the agent's heartbeat, ``{"version", "pid", "at", "busy"}``, so Velvet Display shows whether it runs.
- ``folders.json``: every folder it has timed. When a song is marked as badly timed (Timing/Redo), those folders are
  gone through again, so the song is found and timed the other way; everything already timed is skipped.

A job's folder is any folder on the Mac: the agent runs as the venue's user, outside the sandbox."""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

from . import __version__, redo

LABEL = "com.audiencekit.velvet-align"
REDO_JOB = "redo"
Progress = Callable[[int, int, str, "str | None"], None]
# Runs one folder (the batch, with the models loaded once): the folder, the playlist, force, and the progress hook.
RunFolder = Callable[[Path, "Path | None", bool, Progress], int]


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def heartbeat(jobs: Path, busy: str | None = None) -> None:
    _write(jobs / "agent.json", {"version": __version__, "pid": os.getpid(), "at": time.time(), "busy": busy})


def pending(jobs: Path) -> list[dict]:
    """Jobs not started yet, oldest first."""
    found = []
    for path in sorted(jobs.glob("*.json"), key=lambda p: p.stat().st_mtime):
        if path.name in ("agent.json", "folders.json") or path.name.endswith(".status.json"):
            continue
        job = _read(path)
        if not job or not job.get("folder"):
            continue
        job.setdefault("id", path.stem)
        status = _read(jobs / f"{job['id']}.status.json")
        if status and status.get("state") in ("running", "done", "failed"):
            continue
        found.append(job)
    return found


def folders(jobs: Path) -> list[str]:
    return [f for f in (_read(jobs / "folders.json") or {}).get("folders", []) if isinstance(f, str)]


def remember(jobs: Path, folder: str) -> None:
    known = folders(jobs)
    if folder not in known:
        _write(jobs / "folders.json", {"folders": known + [folder]})


def run_job(jobs: Path, job: dict, run_folder: RunFolder) -> str:
    """Times one job's folder, keeping its status file up to date; its final state."""
    status_path = jobs / f"{job['id']}.status.json"
    counts: Counter[str] = Counter()
    status = {"id": job["id"], "folder": job["folder"], "state": "running", "total": 0, "number": 0, "song": None,
              "counts": {}, "updated": time.time()}
    _write(status_path, status)
    heartbeat(jobs, busy=job["id"])

    def progress(number: int, total: int, song: str, outcome: str | None) -> None:
        if outcome is not None:
            counts[outcome] += 1
        status.update(total=total, number=number, song=song if outcome is None else None, counts=dict(counts),
                      updated=time.time())
        _write(status_path, status)
        heartbeat(jobs, busy=job["id"])

    folder = Path(job["folder"]).expanduser()
    if not folder.is_dir():
        status.update(state="failed", error=f"No folder at {folder}", updated=time.time())
        _write(status_path, status)
        return "failed"
    playlist = Path(job["playlist"]).expanduser() if job.get("playlist") else None
    try:
        code = run_folder(folder, playlist, bool(job.get("force")), progress)
    except Exception as error:  # the agent keeps running for the next job
        status.update(state="failed", error=str(error), updated=time.time())
        _write(status_path, status)
        return "failed"
    if job["id"] != REDO_JOB:
        remember(jobs, str(folder))
    status.update(state="done" if code in (0, 1) else "failed", song=None, updated=time.time())
    _write(status_path, status)
    return status["state"]


def tick(jobs: Path, out: Path, run_folder: RunFolder) -> bool:
    """One look: the next job, else the folders again when a song is waiting to be timed again. Whether it did any."""
    jobs.mkdir(parents=True, exist_ok=True)
    heartbeat(jobs)
    waiting = pending(jobs)
    if waiting:
        run_job(jobs, waiting[0], run_folder)
        return True
    if redo.requests(out):
        for folder in folders(jobs):
            # The redo job's status is replaced each pass; the requests are cleared as each song is timed again.
            (jobs / f"{REDO_JOB}.status.json").unlink(missing_ok=True)
            run_job(jobs, {"id": REDO_JOB, "folder": folder}, run_folder)
            if not redo.requests(out):
                break
        return True
    return False


def watch(jobs: Path, out: Path, run_folder: RunFolder, interval: float = 10) -> None:
    print(f"velvet-align {__version__} watching {jobs}", file=sys.stderr)
    while True:
        try:
            worked = tick(jobs, out, run_folder)
        except OSError as error:
            print(f"Couldn't read the jobs: {error}", file=sys.stderr)
            worked = False
        if not worked:
            time.sleep(interval)


# MARK: launchd

def plist_path() -> Path:
    return Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def agent_plist(python: str = sys.executable) -> dict:
    logs = Path.home() / "Library/Logs/velvet-align.log"
    return {"Label": LABEL, "ProgramArguments": [python, "-m", "velvet_align.cli", "--watch"], "RunAtLoad": True,
            "KeepAlive": True, "ProcessType": "Background", "StandardOutPath": str(logs),
            "StandardErrorPath": str(logs)}


def install(python: str = sys.executable, launchctl: Callable[[list[str]], object] = subprocess.run) -> Path:
    """Writes the launch agent and starts it (again, if it was loaded), so it runs now and at every login."""
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(plistlib.dumps(agent_plist(python)))
    domain = f"gui/{os.getuid()}"
    launchctl(["launchctl", "bootout", domain, str(path)])
    launchctl(["launchctl", "bootstrap", domain, str(path)])
    return path


def uninstall(launchctl: Callable[[list[str]], object] = subprocess.run) -> None:
    path = plist_path()
    launchctl(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)])
    path.unlink(missing_ok=True)
