"""Pinned, range-resumable official DiffBIR v2.1 assets for local screening."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/sd_alternatives_screen_20261016/diffbir"
MANIFEST = OUT / "assets_manifest.json"
REPO = "lxq007/DiffBIR-v2"
NAMES = ("sd2.1-base-zsnr-laionaes5.ckpt", "DiffBIR_v2.1.pt", "realesrgan_s4_swinir_100k.pth")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def request(url, headers=None):
    return urlopen(Request(url, headers={"User-Agent": "PhotoRevival-evaluation/1.0", **(headers or {})}), timeout=90)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(data):
    OUT.mkdir(parents=True, exist_ok=True)
    temp = MANIFEST.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(MANIFEST)


def prepare_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    with request(f"https://huggingface.co/api/models/{REPO}?blobs=true") as r:
        meta = json.load(r)
    entries = []
    for name in NAMES:
        item = next(x for x in meta["siblings"] if x["rfilename"] == name)
        entries.append(dict(name=name, repository=REPO, revision=meta["sha"],
            url=f"https://huggingface.co/{REPO}/resolve/{meta['sha']}/{name}",
            path=f"models/weights/{name}", expected_bytes=item["size"],
            expected_sha256=item["lfs"]["sha256"], status="pending"))
    result = dict(created_at=stamp(), source="Official DiffBIR pretrained_models.py links", assets=entries)
    write_manifest(result)
    return result


def fetch(entry, workers=3):
    path = ROOT / entry["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.stat().st_size == entry["expected_bytes"], f"Preserving size-mismatched existing {path}"
        digest = sha(path)
        assert digest == entry["expected_sha256"], f"Preserving checksum-mismatched existing {path}"
        print(f"Reused verified {entry['name']}", flush=True)
        return dict(status="verified", sha256=digest, actual_bytes=path.stat().st_size, verified_at=stamp(), reused=True)
    pieces = path.with_suffix(path.suffix + ".ranges")
    pieces.mkdir(exist_ok=True)
    size = entry["expected_bytes"]
    ranges = [(n, min(n + 64 * 1024**2, size) - 1) for n in range(0, size, 64 * 1024**2)]
    print(f"Downloading {entry['name']}: {size:,} bytes, {len(ranges)} ranges, {workers} workers", flush=True)

    def get_range(bounds):
        left, right = bounds
        target = pieces / f"{left}-{right}.part"
        expected = right - left + 1
        for attempt in range(20):
            have = target.stat().st_size if target.exists() else 0
            assert have <= expected
            if have == expected:
                return target
            try:
                start = left + have
                url = entry["url"] + f"?download=true&range_start={start}&range_end={right}"
                with request(url, {"Range": f"bytes={start}-{right}"}) as r:
                    assert r.status == 206 and r.headers.get("Content-Range") == f"bytes {start}-{right}/{size}", (r.status, r.headers.get("Content-Range"))
                    with target.open("ab" if have else "wb") as f:
                        while True:
                            b = r.read(min(1024**2, expected - f.tell()))
                            if not b:
                                break
                            f.write(b)
                assert target.stat().st_size == expected, f"Short range: {target.stat().st_size}/{expected} bytes"
                return target
            except Exception as exc:
                print(f"Retry {entry['name']} {left}-{right} attempt {attempt+1}: {type(exc).__name__} {exc!r}", flush=True)
                if attempt == 19:
                    raise
                time.sleep(2)
        raise RuntimeError("Unreachable")

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(get_range, bounds): bounds for bounds in ranges}
        for future in as_completed(futures):
            future.result()
            completed += 1
            print(f"{entry['name']}: {completed}/{len(ranges)} ranges complete", flush=True)
    assembled = path.with_suffix(path.suffix + ".assembled")
    with assembled.open("wb") as dst:
        for left, right in ranges:
            with (pieces / f"{left}-{right}.part").open("rb") as src:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
    assert assembled.stat().st_size == size
    digest = sha(assembled)
    assert digest == entry["expected_sha256"], "Full SHA256 mismatch; preserving range files"
    assembled.replace(path)
    for left, right in ranges:
        part = pieces / f"{left}-{right}.part"
        assert part.resolve().parent == pieces.resolve()
        part.unlink()
    print(f"Verified {entry['name']}: {digest}", flush=True)
    return dict(status="verified", sha256=digest, actual_bytes=size, verified_at=stamp(), reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    workers = max(1, min(args.workers, 12))
    manifest = prepare_manifest()
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(fetch, e, workers): e for e in manifest["assets"]}
        for future in as_completed(pending):
            entry = pending[future]
            try:
                entry.update(future.result())
                entry.pop("error", None)
            except Exception as exc:
                entry.update(status="failed", error=repr(exc))
                errors.append(str(exc))
            write_manifest(manifest)
    if errors:
        raise RuntimeError("; ".join(errors))
    manifest["complete_at"] = stamp()
    write_manifest(manifest)
    print("All DiffBIR assets verified.", flush=True)


if __name__ == "__main__":
    main()
