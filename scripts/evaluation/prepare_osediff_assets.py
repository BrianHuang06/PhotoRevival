"""Fetch only the SD2.1 fp16 components and official OSEDiff restoration weights.

Uses Python's standard library. Downloads are resumable, pinned to repository
revisions, checked before atomic rename, and recorded without loading pickle.
Run from the project root: python scripts/evaluation/prepare_osediff_assets.py
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
HF_REPO = "Manojb/stable-diffusion-2-1-base"
GH_REPO = "cswry/OSEDiff"
LOCK = threading.Lock()
USER_AGENT = "PhotoRevival-OSEDiff-reproducible-asset-fetch/1.0"
WEIGHTS = {
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors",
}
CONFIGS = {
    "model_index.json", "unet/config.json", "vae/config.json",
    "text_encoder/config.json", "scheduler/scheduler_config.json",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def request(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}), timeout=90)


def read_json(url):
    with request(url) as response:
        return json.load(response)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha_file(path, git_blob=False):
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(path, entry):
    if not path.exists() or path.stat().st_size != entry["expected_bytes"]:
        return None
    actual_sha256 = sha_file(path)
    expected = entry.get("expected_sha256")
    if expected and actual_sha256 != expected:
        return None
    git_sha = entry.get("expected_git_blob_sha1")
    if git_sha and sha_file(path, git_blob=True) != git_sha:
        return None
    return actual_sha256


def select_hf_file(item):
    name = item["rfilename"]
    return name in WEIGHTS or name in CONFIGS or (
        name.startswith("tokenizer/") and name.endswith((".json", ".txt"))
    )


def build_manifest():
    print("Resolving immutable HF and GitHub revisions...", flush=True)
    hf = read_json(f"https://huggingface.co/api/models/{HF_REPO}?blobs=true")
    hf_revision = hf["sha"]
    selected = [item for item in hf["siblings"] if select_hf_file(item)]
    missing = (WEIGHTS | CONFIGS) - {item["rfilename"] for item in selected}
    if missing:
        raise RuntimeError(f"Required files absent from HF repository: {sorted(missing)}")
    assets = []
    # Largest file first so the costly transfer starts immediately.
    for item in sorted(selected, key=lambda x: x.get("size", 0), reverse=True):
        name = item["rfilename"]
        lfs = item.get("lfs", {})
        size = item.get("size", lfs.get("size"))
        if size is None:
            raise RuntimeError(f"No trusted size metadata for {name}")
        entry = {
            "source": "huggingface", "repository": HF_REPO, "revision": hf_revision,
            "repository_path": name,
            "url": f"https://huggingface.co/{HF_REPO}/resolve/{hf_revision}/{name}",
            "local_path": f"models/base/osediff_sd21_base/{name}",
            "expected_bytes": size, "status": "pending",
        }
        if lfs.get("sha256"):
            entry["expected_sha256"] = lfs["sha256"]
        elif item.get("blobId"):
            entry["expected_git_blob_sha1"] = item["blobId"]
        else:
            raise RuntimeError(f"No trusted checksum metadata for {name}")
        assets.append(entry)
    gh = read_json(f"https://api.github.com/repos/{GH_REPO}/commits/main")
    gh_revision = gh["sha"]
    checkpoint_path = "preset/models/osediff.pkl"
    metadata = read_json(
        f"https://api.github.com/repos/{GH_REPO}/contents/{checkpoint_path}?ref={gh_revision}"
    )
    if metadata.get("size", 0) < 1_000_000:
        raise RuntimeError("GitHub checkpoint is unexpectedly small; refusing possible LFS pointer")
    assets.append({
        "source": "github", "repository": GH_REPO, "revision": gh_revision,
        "repository_path": checkpoint_path,
        "url": f"https://raw.githubusercontent.com/{GH_REPO}/{gh_revision}/{checkpoint_path}",
        "local_path": "models/weights/osediff.pkl",
        "expected_bytes": metadata["size"], "expected_git_blob_sha1": metadata["sha"],
        "status": "pending",
    })
    return {
        "schema_version": 1, "created_utc": now(),
        "purpose": "Official pretrained OSEDiff screening; no training or checkpoint execution",
        "source_note": "SD2.1 mirror is linked by the official cswry/OSEDiff README.",
        "huggingface_revision": hf_revision, "osediff_code_revision": gh_revision,
        "assets": assets,
    }


def fetch(entry, manifest, manifest_path):
    destination = ROOT / entry["local_path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    digest = check(destination, entry)
    if digest:
        with LOCK:
            entry.update(status="verified", sha256=digest, actual_bytes=destination.stat().st_size,
                         verified_utc=now())
            atomic_json(manifest_path, manifest)
        print(f"Reused verified: {entry['local_path']}", flush=True)
        return
    if destination.exists():
        raise RuntimeError(f"Existing final file failed verification: {destination}; preserving it")
    for attempt in range(1, 6):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > entry["expected_bytes"]:
                raise RuntimeError(f"Partial file exceeds expected size: {part}")
            if offset != entry["expected_bytes"]:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                print(f"Fetching {entry['local_path']} from {offset:,}/{entry['expected_bytes']:,} bytes", flush=True)
                with request(entry["url"], headers) as response:
                    if offset and response.status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-"):
                            raise RuntimeError(f"Invalid resume response: {content_range}")
                        mode = "ab"
                    else:
                        mode, offset = "wb", 0
                    last_report = time.monotonic()
                    with part.open(mode) as handle:
                        while True:
                            chunk = response.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            handle.write(chunk)
                            offset += len(chunk)
                            if offset > entry["expected_bytes"]:
                                raise RuntimeError(f"Response exceeded expected size for {destination}")
                            if time.monotonic() - last_report >= 15:
                                print(f"Progress {entry['repository_path']}: {offset:,}/{entry['expected_bytes']:,} bytes", flush=True)
                                last_report = time.monotonic()
            digest = check(part, entry)
            if not digest:
                actual = part.stat().st_size if part.exists() else 0
                raise RuntimeError(f"Checksum/size check failed: {part} ({actual} bytes)")
            os.replace(part, destination)
            with LOCK:
                entry.update(status="verified", sha256=digest, actual_bytes=destination.stat().st_size,
                             verified_utc=now())
                entry.pop("error", None)
                atomic_json(manifest_path, manifest)
            print(f"Verified {entry['local_path']} sha256={digest}", flush=True)
            return
        except Exception as error:
            with LOCK:
                entry.update(status="retrying" if attempt < 5 else "failed", error=str(error))
                atomic_json(manifest_path, manifest)
            print(f"Attempt {attempt}/5 failed for {entry['local_path']}: {error}", flush=True)
            if attempt == 5:
                raise
            time.sleep(min(attempt * 3, 15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "artifacts/evaluations/osediff_screen_20261016/assets_manifest.json")
    args = parser.parse_args()
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print("Reusing saved immutable revisions from existing manifest.", flush=True)
    else:
        manifest = build_manifest()
        atomic_json(args.manifest, manifest)
    total = sum(item["expected_bytes"] for item in manifest["assets"])
    print(f"Pinned {len(manifest['assets'])} files, {total:,} bytes", flush=True)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, 3))) as pool:
        futures = [pool.submit(fetch, item, manifest, args.manifest) for item in manifest["assets"]]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                errors.append(str(error))
    if errors:
        raise SystemExit("Asset preparation incomplete:\n" + "\n".join(errors))
    manifest["completed_utc"] = now()
    atomic_json(args.manifest, manifest)
    print(f"All assets verified. Manifest: {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
