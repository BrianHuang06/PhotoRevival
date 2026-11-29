"""Acquire the RAM/DAPE checkpoints linked by the official OSEDiff README."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/evaluations/osediff_screen_20261016"
WEIGHTS = ROOT / "models/weights"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "PhotoRevival-OSEDiff-screen/1.0"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path, expected_size=None, expected_sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        digest = sha(path)
        if expected_size is not None:
            assert path.stat().st_size == expected_size
        if expected_sha:
            assert digest == expected_sha
        return dict(url=url, path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                    sha256=digest, verified_lfs_sha256=bool(expected_sha), reused=True)
    part = path.with_suffix(path.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with SESSION.get(url, headers=headers, stream=True, timeout=(30, 60)) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            raise RuntimeError(f"Download returned HTML rather than weights: {r.text[:1200]}")
        if offset and r.status_code != 206:
            offset = 0
        if offset:
            assert r.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
        total = int(r.headers.get("Content-Length", 0)) + offset
        if expected_size:
            assert not total or total == expected_size, (total, expected_size)
        assert total < 6 * 1024**3
        started = last = time.monotonic()
        with part.open("ab" if offset else "wb") as f:
            for chunk in r.iter_content(4 * 1024**2):
                f.write(chunk)
                if time.monotonic() - last > 15:
                    print(json.dumps(dict(file=path.name, downloaded=f.tell(), total=total,
                                          seconds=round(time.monotonic() - started))), flush=True)
                    last = time.monotonic()
        if expected_size:
            assert part.stat().st_size == expected_size
        elif total:
            assert part.stat().st_size == total
        digest = sha(part)
        if expected_sha:
            assert digest == expected_sha
        assert part.stat().st_size > 100000
        part.replace(path)
    return dict(url=url, path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                sha256=digest, verified_lfs_sha256=bool(expected_sha), reused=False)


def parallel_ram(url, path, size, expected_sha):
    """Resume the same approved asset in ranges; stop only this script's serial RAM worker."""
    import psutil
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmd = proc.info["cmdline"] or []
        if proc.pid == os.getpid() or not cmd or cmd[-1] != "ram":
            continue
        matched = any(Path(arg).name == Path(__file__).name for arg in cmd if not arg.startswith("-"))
        if matched:
            print(f"Stopping this experiment's serial RAM downloader PID {proc.pid}; keeping partial bytes", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except psutil.TimeoutExpired:
                raise RuntimeError("Serial downloader did not stop; refusing concurrent write")
    if path.exists():
        return fetch(url, path, size, expected_sha)
    prefix = path.with_suffix(path.suffix + ".part")
    start = prefix.stat().st_size if prefix.exists() else 0
    assert 0 <= start <= size
    pieces = path.with_suffix(path.suffix + ".ranges")
    pieces.mkdir(exist_ok=True)
    chunk_size = 128 * 1024**2
    ranges = [(offset, min(offset + chunk_size, size) - 1) for offset in range(start, size, chunk_size)]
    print(json.dumps({"prefix_bytes_reused": start, "range_count": len(ranges), "workers": 6}), flush=True)

    def chunk(bounds):
        left, right = bounds
        target = pieces / f"{left}-{right}.part"
        have = target.stat().st_size if target.exists() else 0
        expected = right - left + 1
        assert have <= expected
        for attempt in range(4):
            if have == expected:
                return target
            try:
                # Cache key includes the requested range; final checksum still
                # checks the exact original upstream file after assembly.
                request_url = url + f"?download=true&range_start={left + have}&range_end={right}"
                with requests.get(request_url, headers={"Range": f"bytes={left+have}-{right}"},
                                  stream=True, timeout=(30, 60)) as r:
                    r.raise_for_status()
                    assert r.status_code == 206, (r.status_code, r.headers.get("Content-Range"))
                    assert r.headers.get("Content-Range") == f"bytes {left+have}-{right}/{size}"
                    with target.open("ab" if have else "wb") as f:
                        for data in r.iter_content(1024**2):
                            f.write(data)
                have = target.stat().st_size
                assert have == expected
                print(f"RAM range verified length: {left}-{right}", flush=True)
                return target
            except Exception as exc:
                have = target.stat().st_size if target.exists() else 0
                print(f"RAM range retry {left}-{right} attempt={attempt+1}: {exc}", flush=True)
                if attempt == 3:
                    raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(chunk, ranges))
    assembled = path.with_suffix(path.suffix + ".assembled")
    with assembled.open("wb") as dst:
        if prefix.exists():
            with prefix.open("rb") as src:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
        for part in paths:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
    assert assembled.stat().st_size == size
    digest = sha(assembled)
    assert digest == expected_sha, "Full RAM checksum mismatch; preserving all pieces"
    assembled.replace(path)
    # Delete only exact intermediate files created for this successful download.
    for item in paths:
        assert item.resolve().parent == pieces.resolve()
        item.unlink()
    if prefix.exists():
        prefix.unlink()
    return dict(url=url, path=path.relative_to(ROOT).as_posix(), bytes=size, sha256=digest,
                verified_lfs_sha256=True, reused=False, range_workers=6, prefix_reused_bytes=start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asset", choices=["ram", "ram-parallel", "dape"])
    args = ap.parse_args()
    if args.asset in {"ram", "ram-parallel"}:
        api = "https://huggingface.co/api/spaces/xinyu1205/recognize-anything"
        r = SESSION.get(api, timeout=30); r.raise_for_status()
        revision = r.json()["sha"]
        r = SESSION.get(f"{api}/tree/{revision}?recursive=true", timeout=30); r.raise_for_status()
        entry = next(x for x in r.json() if x["path"] == "ram_swin_large_14m.pth")
        url = f"https://huggingface.co/spaces/xinyu1205/recognize-anything/resolve/{revision}/ram_swin_large_14m.pth"
        downloader = parallel_ram if args.asset == "ram-parallel" else fetch
        record = downloader(url, WEIGHTS / "ram_swin_large_14m.pth", entry["size"], entry["lfs"]["oid"])
        record["revision"] = revision
    else:
        url = "https://drive.usercontent.google.com/download?id=1KIV6VewwO2eDC9g4Gcvgm-a0LDI7Lmwm&export=download&confirm=t"
        record = fetch(url, WEIGHTS / "osediff_DAPE.pth")
        record["official_source"] = "https://github.com/cswry/OSEDiff#dependent-models"
    OUT.mkdir(parents=True, exist_ok=True)
    name = "ram" if args.asset == "ram-parallel" else args.asset
    (OUT / f"{name}_asset.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
