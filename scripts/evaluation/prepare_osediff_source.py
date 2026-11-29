"""Fetch the small, version-pinned official sources needed by OSEDiff inference.

Standard library only. This does not install packages, load a model, download
model weights, or upload project files. The main agent runs this with network
access; source and tokenizer files are verified against upstream blob hashes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
GH_REPO = "cswry/OSEDiff"
BERT_REPO = "google-bert/bert-base-uncased"
MAX_FILE_BYTES = 3 * 1024**2
MAX_TOTAL_BYTES = 20 * 1024**2
USER_AGENT = "PhotoRevival-OSEDiff-small-source-fetch/1.0"
EXPLICIT_FILES = {
    "my_utils/vaehook.py", "my_utils/devices.py",
    "my_utils/wavelet_color_fix.py", "my_utils/__init__.py",
    "osediff.py", "test_osediff.py", "models/autoencoder_kl.py",
    "models/unet_2d_condition.py", "README.md", "requirements.txt",
    "LICENSE", "LICENSE.txt", "LICENSE.md",
}
REQUIRED_FILES = {
    "ram/__init__.py", "ram/models/ram_lora.py",
    "my_utils/vaehook.py", "my_utils/devices.py",
    "my_utils/wavelet_color_fix.py", "osediff.py", "test_osediff.py",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_bytes(url: str, limit: int = MAX_FILE_BYTES) -> bytes:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=45) as response:
        content = response.read(limit + 1)
    if len(content) > limit:
        raise RuntimeError(f"Response exceeds allowed {limit} bytes: {url}")
    return content


def get_json(url: str):
    return json.loads(get_bytes(url, MAX_TOTAL_BYTES))


def blob_sha(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def safe_path(directory: Path, relative: str) -> Path:
    parts = PurePosixPath(relative).parts
    if not parts or any(part in {".", ".."} for part in parts) or PurePosixPath(relative).is_absolute():
        raise ValueError(f"Unsafe upstream path: {relative}")
    result = directory.joinpath(*parts).resolve()
    if not result.is_relative_to(directory.resolve()):
        raise ValueError(f"Path escapes destination: {relative}")
    return result


def fetch_small(entry: dict, directory: Path) -> dict:
    size = entry["expected_bytes"]
    if not isinstance(size, int) or not 0 <= size <= MAX_FILE_BYTES:
        raise RuntimeError(f"Unexpected small-file size: {entry['repository_path']} {size}")
    destination = safe_path(directory, entry["repository_path"])

    def verified(content: bytes) -> bool:
        return len(content) == size and (
            (not entry.get("expected_git_blob_sha1") or blob_sha(content) == entry["expected_git_blob_sha1"])
            and (not entry.get("expected_sha256") or hashlib.sha256(content).hexdigest() == entry["expected_sha256"])
        )

    if destination.exists():
        content = destination.read_bytes()
        if not verified(content):
            raise RuntimeError(f"Existing file differs from locked upstream; refusing overwrite: {destination}")
        reused = True
    else:
        content = get_bytes(entry["url"])
        if not verified(content):
            raise RuntimeError(f"Upstream size/hash mismatch: {entry['repository_path']}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".part")
        temp.write_bytes(content)
        os.replace(temp, destination)
        reused = False
    return dict(entry, local_path=str(destination), actual_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(), status="verified", reused=reused)


def resolve_revision(requested: str | None, asset_manifest: Path) -> str:
    if requested:
        revision = requested
    elif asset_manifest.is_file():
        revision = json.loads(asset_manifest.read_text(encoding="utf-8"))["osediff_code_revision"]
        print(f"Reusing model manifest OSEDiff revision: {revision}", flush=True)
    else:
        revision = get_json(f"https://api.github.com/repos/{GH_REPO}/commits/main")["sha"]
        print(f"No model manifest yet; resolved OSEDiff main to: {revision}", flush=True)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError("Supply a full immutable 40-character Git commit SHA")
    return revision


def prepare_source(destination: Path, revision: str, dape_path: Path) -> dict:
    tree = get_json(f"https://api.github.com/repos/{GH_REPO}/git/trees/{revision}?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree was truncated; cannot verify complete selection")
    dape_entry = next((entry for entry in tree["tree"] if entry["path"] == "preset/models/DAPE.pth"), None)
    if dape_entry is None:
        raise RuntimeError("DAPE checkpoint absent from pinned official repository")
    dape_record = {"local_path": str(dape_path), "expected_git_blob_sha1": dape_entry["sha"],
                   "expected_bytes": dape_entry["size"], "downloaded_by_this_script": False}
    if dape_path.is_file():
        dape_content = dape_path.read_bytes()
        if len(dape_content) != dape_entry["size"] or blob_sha(dape_content) != dape_entry["sha"]:
            raise RuntimeError("Existing Google Drive DAPE does not match the pinned official GitHub blob")
        dape_record.update(status="verified", sha256=hashlib.sha256(dape_content).hexdigest())
        print("Existing DAPE checkpoint matches pinned official GitHub blob.", flush=True)
    else:
        dape_record["status"] = "not_present"
    selected = [entry for entry in tree["tree"] if entry["type"] == "blob" and (
        entry["path"] in EXPLICIT_FILES
        or (entry["path"].startswith("ram/") and entry["path"].endswith((".py", ".json", ".txt")))
    )]
    missing = REQUIRED_FILES - {entry["path"] for entry in selected}
    if missing:
        raise RuntimeError(f"Required official source paths absent: {sorted(missing)}")
    total = sum(entry.get("size", MAX_TOTAL_BYTES + 1) for entry in selected)
    if total > MAX_TOTAL_BYTES:
        raise RuntimeError(f"Source selection unexpectedly large: {total} bytes")
    manifest = {
        "schema_version": 1, "created_utc": now(), "repository": GH_REPO,
        "revision": revision, "selection": "RAM Python/config/tag text plus inference utilities and audit sources",
        "total_expected_bytes": total, "files": [],
        "existing_dape_verification": dape_record,
        "external_weights_not_downloaded": {
            "dape": f"https://raw.githubusercontent.com/{GH_REPO}/{revision}/preset/models/DAPE.pth",
            "ram": "https://huggingface.co/spaces/xinyu1205/recognize-anything/resolve/main/ram_swin_large_14m.pth",
        },
    }
    manifest_path = destination / "source_manifest.json"
    for index, item in enumerate(sorted(selected, key=lambda entry: entry["path"]), 1):
        name = item["path"]
        print(f"Source {index}/{len(selected)}: {name}", flush=True)
        entry = {
            "repository_path": name, "revision": revision,
            "url": f"https://raw.githubusercontent.com/{GH_REPO}/{revision}/{quote(name)}",
            "expected_bytes": item["size"], "expected_git_blob_sha1": item["sha"],
        }
        manifest["files"].append(fetch_small(entry, destination))
        atomic_json(manifest_path, manifest)
    manifest["completed_utc"] = now()
    manifest["status"] = "verified"
    atomic_json(manifest_path, manifest)
    (destination / "REVISION").write_text(revision + "\n", encoding="ascii")
    return manifest


def prepare_bert(destination: Path) -> dict:
    metadata = get_json(f"https://huggingface.co/api/models/{BERT_REPO}?blobs=true")
    revision = metadata["sha"]
    required = {"vocab.txt", "tokenizer_config.json", "config.json"}
    selected = [entry for entry in metadata["siblings"] if entry["rfilename"] in required | {"special_tokens_map.json"}]
    missing = required - {entry["rfilename"] for entry in selected}
    if missing:
        raise RuntimeError(f"BERT tokenizer files missing: {sorted(missing)}")
    manifest = {
        "schema_version": 1, "created_utc": now(), "repository": BERT_REPO,
        "revision": revision, "selection": "BertTokenizer text/config files only, no BERT model weights", "files": [],
    }
    for item in selected:
        name = item["rfilename"]
        lfs = item.get("lfs") or {}
        entry = {
            "repository_path": name, "revision": revision,
            "url": f"https://huggingface.co/{BERT_REPO}/resolve/{revision}/{quote(name)}",
            "expected_bytes": item.get("size", lfs.get("size")),
        }
        if lfs.get("sha256"):
            entry["expected_sha256"] = lfs["sha256"]
        elif item.get("blobId"):
            entry["expected_git_blob_sha1"] = item["blobId"]
        else:
            raise RuntimeError(f"No trusted upstream hash for BERT {name}")
        print(f"BERT tokenizer: {name}", flush=True)
        manifest["files"].append(fetch_small(entry, destination))
        atomic_json(destination / "tokenizer_manifest.json", manifest)
    manifest.update(status="verified", completed_utc=now())
    atomic_json(destination / "tokenizer_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Immutable official OSEDiff commit SHA; otherwise reuse the model asset manifest")
    parser.add_argument("--asset-manifest", type=Path, default=ROOT / "artifacts/evaluations/osediff_screen_20261016/assets_manifest.json")
    parser.add_argument("--repo-dir", type=Path, default=ROOT / "third_party/OSEDiff")
    parser.add_argument("--bert-dir", type=Path, default=ROOT / "models/base/bert-base-uncased")
    parser.add_argument("--dape-path", type=Path, default=ROOT / "models/weights/osediff_DAPE.pth")
    parser.add_argument("--skip-bert", action="store_true")
    args = parser.parse_args()
    revision = resolve_revision(args.revision, args.asset_manifest)
    source = prepare_source(args.repo_dir.resolve(), revision, args.dape_path.resolve())
    bert = None if args.skip_bert else prepare_bert(args.bert_dir.resolve())
    print(json.dumps({"source_revision": revision, "source_file_count": len(source["files"]),
                      "source_manifest": str(args.repo_dir / "source_manifest.json"),
                      "bert_revision": bert["revision"] if bert else None}, indent=2), flush=True)


if __name__ == "__main__":
    main()
