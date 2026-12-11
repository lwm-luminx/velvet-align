"""Publishes the ONNX files models/export_onnx.py made to Love Wins Media's Hugging Face organization, each in its own
model repository with the upstream license, a NOTICE that says what was changed, and a model card naming the exact
checkpoint, the conversion script and its checks. Then prints the pins for src/download.rs.

    pip install huggingface_hub
    hf auth login                     # a write token for the organization; the person running this signs in
    python models/publish.py /path/to/models --dry-run      # writes the repository folders only, to look at
    python models/publish.py /path/to/models                # uploads wav2vec2

htdemucs is left out unless --include-htdemucs is given: its weights' license is not clear (see models/README.md).
Instead, --backup-htdemucs FILE keeps a copy of the htdemucs.onnx velvet-align pins (StemSplitio's) in a PRIVATE
repository, never served to anyone, so the apps can be switched quickly if the public file disappears.
MIT licensed, like the rest of velvet-align."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORGANIZATION = "lwm-luminx"
SCRIPT_URL = "https://github.com/lwm-luminx/velvet-align/blob/{commit}/models/export_onnx.py"

REPOSITORIES = {
    "wav2vec2": {
        "repository": "wav2vec2-large-robust-ft-libri-960h-onnx",
        "license": "apache-2.0",
        "license_file": HERE / "licenses" / "Apache-2.0.txt",
        "base_model": "facebook/wav2vec2-large-robust-ft-libri-960h",
        "title": "wav2vec2-large-robust-ft-libri-960h, as ONNX",
        "about": (
            "Meta's [`facebook/wav2vec2-large-robust-ft-libri-960h`](https://huggingface.co/facebook/"
            "wav2vec2-large-robust-ft-libri-960h), pretrained on Libri-Light, CommonVoice, Switchboard and Fisher and "
            "fine-tuned on LibriSpeech 960h, released by Meta under the Apache License 2.0. This repository holds the "
            "same weights converted to ONNX: the CTC letter logits for 16 kHz audio, `input` [1, samples] to `output` "
            "[1, frames, 32]."
        ),
        "terms": (
            "The weights are Meta's, under the Apache License 2.0 (LICENSE). The conversion is Love Wins Media's "
            "(NOTICE). Meta's model card names the training data; this repository adds none."
        ),
    },
    "htdemucs": {
        "repository": "htdemucs-onnx",
        "license": "other",
        "license_file": None,
        "base_model": None,
        "title": "htdemucs, as ONNX",
        "about": (
            "Meta's Hybrid Transformer Demucs (`htdemucs`) from [facebookresearch/demucs](https://github.com/"
            "facebookresearch/demucs), converted to ONNX: the network between Demucs's spectrogram and its inverse "
            "(`mix`, `mag` to `spec`, `wave`)."
        ),
        "terms": (
            "Demucs's code is MIT licensed. Its README says the license of the trained weights is not clear, because "
            "they were trained on MUSDB HQ (some of whose tracks are for research only) and 800 more songs. Love Wins "
            "Media grants no rights in these weights beyond whatever Meta grants."
        ),
    },
}


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout.strip()


def card(name: str, spec: dict, meta: dict, commit: str, size: int) -> str:
    provenance = meta.get("provenance", {})
    if provenance.get("untrained"):
        raise SystemExit(f"{name}.json is from an untrained test model; export the real one first")
    source = (f"`{spec['base_model']}` at revision `{provenance['revision']}`" if name == "wav2vec2"
              else f"`{provenance['checkpoint']}` (SHA-256 `{provenance.get('checkpoint_sha256')}`)")
    tools = ", ".join(f"{k} {v}" for k, v in meta.get("tools", {}).items())
    check = ", ".join(f"{k} {v:.3g}" for k, v in meta.get("check", {}).items())
    front = ["---", f"license: {spec['license']}", "library_name: onnx", "tags:", "- onnx", "- velvet-align"]
    if spec["base_model"]:
        front.append(f"base_model: {spec['base_model']}")
    front += ["---", ""]
    return "\n".join(front + [
        f"# {spec['title']}",
        "",
        spec["about"],
        "",
        "## What was changed",
        "",
        "Only the file format. The weights were traced from PyTorch to ONNX as they are: nothing was retrained, "
        "fine-tuned, pruned or quantized.",
        "",
        f"- Converted from: {source}",
        f"- By: [`models/export_onnx.py`]({SCRIPT_URL.format(commit=commit)}) in "
        "[velvet-align](https://github.com/lwm-luminx/velvet-align) (MIT), commit "
        f"`{commit}`, which anyone can run to make an equivalent file",
        f"- With: {tools}",
        f"- Checked against PyTorch on noise: {check}",
        f"- `{name}.onnx`: {size:,} bytes, SHA-256 `{meta['sha256']}`",
        "",
        "## Terms",
        "",
        spec["terms"],
        "",
        "Provided as is, without warranty of any kind.",
        "",
    ])


def notice(name: str, spec: dict, commit: str) -> str:
    return (f"{spec['title']}\n\n"
            "This product includes software and model weights developed by Meta Platforms, Inc. and affiliates.\n\n"
            f"{name}.onnx was converted to ONNX by Love Wins Media, Inc. with velvet-align's models/export_onnx.py "
            f"(MIT), commit {commit}. The conversion changed the file format only; the weights are unchanged.\n")


def stage(folder: Path, name: str, spec: dict, commit: str) -> Path:
    meta = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    onnx = folder / f"{name}.onnx"
    size = onnx.stat().st_size
    out = folder / "publish" / spec["repository"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # A hard link: the ONNX files are large, and the upload reads them as they are.
    (out / onnx.name).hardlink_to(onnx)
    (out / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "README.md").write_text(card(name, spec, meta, commit, size), encoding="utf-8")
    (out / "NOTICE").write_text(notice(name, spec, commit), encoding="utf-8")
    if spec["license_file"]:
        shutil.copyfile(spec["license_file"], out / "LICENSE")
    return out


HTDEMUCS_PIN = "68d0bf16428ef66e692cdff8a9ccf28f1ef3f69440d57e58605a4cc55fcc5e74"  # src/download.rs HTDEMUCS


def backup_htdemucs(file: Path, organization: str) -> None:
    """Uploads StemSplitio's htdemucs.onnx, unchanged, to a private repository, after checking it is the pinned file."""
    import hashlib

    digest = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != HTDEMUCS_PIN:
        raise SystemExit(f"{file} is not the pinned htdemucs.onnx ({digest.hexdigest()})")
    from huggingface_hub import HfApi

    api = HfApi()
    repository = f"{organization}/htdemucs-onnx-backup"
    api.create_repo(repository, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repository).private:
        raise SystemExit(f"{repository} is public; make it private before backing up to it")
    info = api.upload_file(path_or_fileobj=str(file), path_in_repo="htdemucs.onnx", repo_id=repository,
                           commit_message="Private backup of StemSplitio/htdemucs-onnx's htdemucs.onnx, unchanged")
    print(f"Backed up to private {repository} at {info.oid}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", type=Path, help="the folder export_onnx.py wrote")
    parser.add_argument("--organization", default=ORGANIZATION)
    parser.add_argument("--include-htdemucs", action="store_true",
                        help="also publish htdemucs, whose weights' license is not clear")
    parser.add_argument("--dry-run", action="store_true", help="write the repository folders, upload nothing")
    parser.add_argument("--backup-htdemucs", type=Path, metavar="FILE",
                        help="keep the pinned htdemucs.onnx in a private repository (not published)")
    args = parser.parse_args()
    if args.backup_htdemucs:
        backup_htdemucs(args.backup_htdemucs, args.organization)
    commit = git_commit()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "export_onnx.py", "publish.py"], cwd=HERE,
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty and not args.dry_run:
        raise SystemExit("models/ has uncommitted changes; the card must point at the commit that made the files")
    names = ["wav2vec2"] + (["htdemucs"] if args.include_htdemucs else [])
    pins = []
    for name in names:
        spec = REPOSITORIES[name]
        out = stage(args.models, name, spec, commit)
        repository = f"{args.organization}/{spec['repository']}"
        print(f"{name}: {out}")
        if args.dry_run:
            continue
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repository, repo_type="model", exist_ok=True)
        info = api.upload_folder(repo_id=repository, folder_path=out,
                                 commit_message=f"{name}.onnx from velvet-align {commit[:12]}")
        revision = info.oid
        meta = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}.onnx"
        pins.append(f'{name}: url "{url}", sha256 "{meta["sha256"]}", bytes {(out / (name + ".onnx")).stat().st_size}')
        print(f"Uploaded {repository} at {revision}")
    if pins:
        print("\nPins for src/download.rs (and staff-kit's VelvetAlignModels.swift):")
        print("\n".join(pins))


if __name__ == "__main__":
    main()
