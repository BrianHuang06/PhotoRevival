"""Pinned, checksum-verified SD1.5 inpainting assets; standard library only.

Local SD1.5 components are copied only when identical to the pinned repository.
Large files use bounded parallel byte ranges and resumable partial range files.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"
REVISION = "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
BASE = ROOT / "models/base/sd15_inpainting_fp16"
REUSE = ROOT / "models/base/sd15_official_fp16"
MANIFEST = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016/sd15/assets_manifest.json"
FILES = ["model_index.json", "scheduler/scheduler_config.json", "unet/config.json",
         "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
         "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/config.json",
         "text_encoder/model.fp16.safetensors", "tokenizer/merges.txt",
         "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json"]

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def request(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": "PhotoRevival-SD15-screen/1.0", **(headers or {})}), timeout=90)

def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def valid(path, asset):
    if not path.is_file() or path.stat().st_size != asset["bytes"]:
        return False
    return digest(path, git=asset["hash_type"] == "git_blob_sha1") == asset["expected_hash"]

def manifest():
    if MANIFEST.exists():
        value = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if value["revision"] != REVISION or value["repository"] != REPO:
            raise RuntimeError("Existing asset manifest has a different pinned repository")
        return value
    with request(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true") as r:
        meta = json.load(r)
    if meta["sha"] != REVISION:
        raise RuntimeError("Repository revision mismatch")
    siblings = {x["rfilename"]: x for x in meta["siblings"]}
    assets = []
    for name in FILES:
        item = siblings[name]
        lfs = item.get("lfs") or {}
        size = item.get("size", lfs.get("size"))
        expected = lfs.get("sha256") or item.get("blobId")
        if not size or not expected:
            raise RuntimeError(f"Missing trusted file metadata: {name}")
        assets.append(dict(name=name, bytes=size, expected_hash=expected,
                           hash_type="sha256" if lfs.get("sha256") else "git_blob_sha1",
                           local_path=(BASE / name).relative_to(ROOT).as_posix(),
                           url=f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", status="pending"))
    value = dict(repository=REPO, revision=REVISION, assets=assets,
                 source_note="Community mirror of retired Runway SD1.5 inpainting; not a newly trained model.",
                 license="CreativeML OpenRAIL-M", partial_files_are_not_model_assets=True)
    write(MANIFEST, value)
    return value

def segment(asset, folder, start, end):
    target = folder / f"{start}-{end}.part"
    total = end - start + 1
    for attempt in range(20):
        offset = target.stat().st_size if target.exists() else 0
        if offset == total:
            return target
        if offset > total:
            raise RuntimeError(f"Oversized partial range, preserving: {target}")
        try:
            begin = start + offset
            range_url = asset["url"] + f"?photorevival_range={begin}-{end}"
            with request(range_url, {"Range": f"bytes={begin}-{end}"}) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or content_range != f"bytes {begin}-{end}/{asset['bytes']}":
                    raise RuntimeError(f"Server did not honor exact range: {content_range}")
                with target.open("ab") as handle:
                    while offset < total:
                        block = response.read(min(1024**2, total - offset))
                        if not block:
                            break
                        handle.write(block)
                        offset += len(block)
            if offset != total:
                raise RuntimeError(f"Short response: {offset}/{total}")
            print(f"Range complete {asset['name']} {start}-{end}", flush=True)
            return target
        except Exception as exc:
            print(f"Retry {attempt + 1}/20 {asset['name']} range {start}-{end}: {type(exc).__name__} {exc!r}", flush=True)
            if attempt == 19:
                raise
            time.sleep(min(2 * (attempt + 1), 10))
    raise AssertionError("unreachable")

def fetch(asset, workers):
    target = ROOT / asset["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target, asset):
        return "verified_existing"
    if target.exists():
        raise RuntimeError(f"Existing final asset failed checksum, preserving: {target}")
    candidate = REUSE / asset["name"]
    if valid(candidate, asset):
        shutil.copyfile(candidate, target)
        if not valid(target, asset):
            raise RuntimeError("Copied asset checksum failed")
        return "copied_identical_local_sd15_component"
    part = target.with_suffix(target.suffix + ".part")
    if asset["bytes"] >= 32 * 1024**2:
        folder = target.with_suffix(target.suffix + ".ranges")
        folder.mkdir(exist_ok=True)
        size = 64 * 1024**2
        ranges = [(start, min(asset["bytes"] - 1, start + size - 1)) for start in range(0, asset["bytes"], size)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(segment, asset, folder, start, end) for start, end in ranges]
            paths = [future.result() for future in futures]
        with part.open("wb") as handle:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, handle, 8 * 1024**2)
    else:
        for attempt in range(6):
            try:
                with request(asset["url"]) as r, part.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if not valid(part, asset):
                    raise RuntimeError("Small file checksum/size mismatch")
                break
            except Exception as exc:
                print(f"Retry {attempt + 1}/6 {asset['name']}: {type(exc).__name__} {exc!r}", flush=True)
                if attempt == 5:
                    raise
                time.sleep(2)
    if not valid(part, asset):
        raise RuntimeError(f"Full assembled checksum mismatch: {part}; preserving partials")
    os.replace(part, target)
    return "downloaded_pinned_verified"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    value = manifest()
    print(f"Pinned {REPO}@{REVISION}; {len(value['assets'])} assets", flush=True)
    if args.metadata_only:
        return
    for asset in sorted(value["assets"], key=lambda x: x["bytes"], reverse=True):
        mode = fetch(asset, max(1, min(args.workers, 8)))
        asset.update(status="verified", acquisition=mode, sha256=digest(ROOT / asset["local_path"]))
        write(MANIFEST, value)
        print(f"{mode}: {asset['name']}", flush=True)
    value["complete"] = True
    write(MANIFEST, value)

if __name__ == "__main__":
    main()
