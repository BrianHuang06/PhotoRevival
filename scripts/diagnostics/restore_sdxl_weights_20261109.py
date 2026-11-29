"""Restore only official SDXL Inpainting fp16 files to D, with pinned hashes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import threading
import time
import requests

REPO = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
DEST = Path("D:/PhotoRevivalData/models/sdxl-inpainting-0.1")
LOCK = threading.Lock()
MIRROR_REVISION = None


def say(text):
    with LOCK:
        print(text, flush=True)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def get_json(url):
    response = requests.get(url, timeout=(20, 60))
    response.raise_for_status()
    return response.json()


def fetch(entry, revision):
    path = (DEST / entry["path"]).resolve()
    path.relative_to(DEST.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = entry.get("lfs", {}).get("oid")
    if path.is_file() and path.stat().st_size == entry["size"] and (not expected or digest(path) == expected):
        return {"path": entry["path"], "bytes": path.stat().st_size, "sha256": digest(path)}
    part = path.with_name(path.name + ".download-part")
    for attempt in range(1, 6):
        try:
            offset = part.stat().st_size if part.is_file() else 0
            if offset != entry["size"]:
                url = f'https://huggingface.co/{REPO}/resolve/{revision}/{entry["path"]}?download=true&request_time={time.time_ns()}'
                session = requests.Session()
                if expected and MIRROR_REVISION:
                    url = f'https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1/resolve/{MIRROR_REVISION}/{entry["path"]}?request_time={time.time_ns()}'
                    session.trust_env = False
                with session.get(url, headers={"Range": f"bytes={offset}-"} if offset else {},
                                  stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    append = offset > 0 and response.status_code == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Incorrect resume range")
                    if not append:
                        offset = 0
                    last = time.monotonic()
                    with part.open("ab" if append else "wb") as handle:
                        for chunk in response.iter_content(4 * 1024**2):
                            handle.write(chunk)
                            offset += len(chunk)
                            if time.monotonic() - last > 20:
                                say(f'{entry["path"]}: {offset / 1024**2:.0f}/{entry["size"] / 1024**2:.0f} MiB')
                                last = time.monotonic()
            checksum = digest(part)
            if part.stat().st_size != entry["size"] or (expected and checksum != expected):
                part.write_bytes(b"")  # Only this downloader's invalid partial payload.
                raise ValueError("Size or SHA256 mismatch")
            part.replace(path)
            say("Verified " + entry["path"])
            return {"path": entry["path"], "bytes": path.stat().st_size, "sha256": checksum}
        except (requests.RequestException, ValueError) as error:
            say(f'{entry["path"]}: attempt {attempt}/5 {type(error).__name__}: {error}')
            if attempt == 5:
                raise
            time.sleep(2)


def main():
    global MIRROR_REVISION
    assert DEST.resolve().is_relative_to(Path("D:/PhotoRevivalData/models").resolve())
    DEST.mkdir(parents=True, exist_ok=True)
    provenance = DEST / "restoration_source.json"
    if provenance.exists():
        metadata = json.loads(provenance.read_text(encoding="utf-8"))
        assert metadata["repo"] == REPO
        revision = metadata["revision"]
    else:
        revision = get_json(f"https://huggingface.co/api/models/{REPO}")["sha"]
    entries = get_json(f"https://huggingface.co/api/models/{REPO}/tree/{revision}?recursive=true&limit=1000")
    selected = [e for e in entries if e["type"] == "file" and (
        e["path"].endswith(".fp16.safetensors") or
        e["path"].endswith((".json", ".txt")) or e["path"] == "README.md")]
    weights = [e for e in selected if e["path"].endswith(".safetensors")]
    assert len(weights) == 4 and {e['path'].split('/')[0] for e in weights} == {"unet", "vae", "text_encoder", "text_encoder_2"}
    mirror = get_json("https://modelscope.cn/api/v1/models/AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1/repo/files?Revision=master&Recursive=true")
    mirror_files = {f['Path']: f for f in mirror['Data']['Files']}
    for entry in weights:
        match = mirror_files[entry['path']]
        assert entry['lfs']['oid'] == match['Sha256'] and entry['size'] == match['Size']
    MIRROR_REVISION = mirror_files[weights[0]['path']]['Revision']
    metadata = {"repo": REPO, "revision": revision, "destination": str(DEST),
                "total_bytes": sum(e["size"] for e in selected), "files": selected,
                "status": "downloading", "lora_restored": False}
    metadata.update(mirror="AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1",
                    mirror_revision=MIRROR_REVISION, mirror_matches_official_weight_hashes=True)
    provenance.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    say(f'Pinned {revision}, {len(selected)} files, {metadata["total_bytes"] / 1024**3:.2f} GiB -> {DEST}')
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda e: fetch(e, revision), selected))
    metadata.update(status="complete_sha256_verified", verified_files=results)
    provenance.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    say("COMPLETE: all base weights verified; historical LoRA is not restored")


if __name__ == "__main__":
    main()
