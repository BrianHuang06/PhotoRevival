"""Fetch official timm encoder safetensors, pin revision and verify remote LFS."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import requests
import time

ROOT = Path(__file__).resolve().parents[2]
REPOS = ("timm/resnet18.a1_in1k", "timm/mobilenetv3_large_100.ra_in1k")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    for repo in REPOS:
        out = ROOT / "models/weights/detector_zoo" / repo.split("/")[1]
        out.mkdir(parents=True, exist_ok=True)
        provenance = out / "provenance.json"
        if provenance.exists():
            data = json.loads(provenance.read_text())
            assert all(sha(out / name) == digest for name, digest in data["files_sha256"].items())
            print("Already verified", repo, flush=True)
            continue
        response = requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=(30, 90))
        response.raise_for_status()
        info = response.json()
        revision = info["sha"]
        asset = next(s for s in info["siblings"] if s["rfilename"] == "model.safetensors")
        expected = asset["lfs"]["sha256"]
        hashes = {}
        for name in ("config.json", "README.md", "model.safetensors"):
            path = out / name
            if not path.exists():
                if name == "model.safetensors":
                    partial = path.with_suffix(path.suffix + ".part")
                    total = asset["lfs"]["size"]
                    while not partial.exists() or partial.stat().st_size < total:
                        offset = partial.stat().st_size if partial.exists() else 0
                        end = min(total - 1, offset + 4 * 1024 * 1024 - 1)
                        for attempt in range(5):
                            try:
                                result = requests.get(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true&offset={offset}",
                                      headers={"Range": f"bytes={offset}-{end}"}, timeout=(30, 90))
                                result.raise_for_status()
                                if result.status_code == 206:
                                    assert result.headers["Content-Range"].startswith(f"bytes {offset}-")
                                    assert len(result.content) == end - offset + 1
                                    with partial.open("ab") as stream:
                                        stream.write(result.content)
                                else:
                                    assert offset == 0 and len(result.content) == total
                                    partial.write_bytes(result.content)
                                print(repo, partial.stat().st_size, "/", total, flush=True)
                                break
                            except (requests.RequestException, AssertionError) as error:
                                print("Retry range", repo, offset, type(error).__name__, flush=True)
                                if attempt == 4:
                                    raise
                                time.sleep(1)
                    assert partial.stat().st_size == total and sha(partial) == expected
                    partial.replace(path)
                    hashes[name] = sha(path)
                    continue
                result = requests.get(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", stream=True, timeout=(30, 180))
                result.raise_for_status()
                partial = path.with_suffix(path.suffix + ".part")
                with partial.open("wb") as stream:
                    for block in result.iter_content(1024 * 1024):
                        if block:
                            stream.write(block)
                partial.replace(path)
            hashes[name] = sha(path)
        assert hashes["model.safetensors"] == expected
        provenance.write_text(json.dumps({"repo": repo, "revision": revision, "source": f"https://huggingface.co/{repo}/tree/{revision}",
                  "remote_lfs_sha256": expected, "files_sha256": hashes}, indent=2), encoding="utf-8")
        print("Downloaded and LFS verified", repo, revision, (out / "model.safetensors").stat().st_size, flush=True)


if __name__ == "__main__":
    main()
