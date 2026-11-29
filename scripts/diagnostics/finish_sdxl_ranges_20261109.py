"""Finish this task's verified SDXL downloads using bounded concurrent ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import time
import requests
import psutil

DEST = Path("D:/PhotoRevivalData/models/sdxl-inpainting-0.1").resolve()
BLOCK = 64 * 1024**2


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    # Stop only this task's exact sequential downloader before touching its parts.
    for process in psutil.process_iter(['cmdline']):
        args = process.info['cmdline'] or []
        if args and args[-1].replace('\\', '/').endswith('scripts/diagnostics/restore_sdxl_weights_20261109.py'):
            print(f'Stopping own sequential downloader PID {process.pid}', flush=True)
            process.terminate()
            process.wait(timeout=15)
    source_path = DEST / 'restoration_source.json'
    source = json.loads(source_path.read_text())
    assert source['mirror_matches_official_weight_hashes'] is True
    revision = source['mirror_revision']
    jobs, plans = [], []
    for entry in source['files']:
        path = (DEST / entry['path']).resolve()
        path.relative_to(DEST)
        expected = entry.get('lfs', {}).get('oid')
        if path.is_file() and path.stat().st_size == entry['size'] and (not expected or sha(path) == expected):
            continue
        assert expected, 'Only unfinished hash-verified weights are supported'
        part = path.with_name(path.name + '.download-part')
        offset = part.stat().st_size if part.exists() else 0
        assert offset <= entry['size']
        pieces = []
        for start in range(offset, entry['size'], BLOCK):
            end = min(start + BLOCK, entry['size']) - 1
            piece = path.with_name(path.name + f'.range-{start}-{end}')
            piece.resolve().relative_to(DEST)
            jobs.append((entry, start, end, piece))
            pieces.append(piece)
        plans.append((entry, path, part, pieces))
    print(f'{len(jobs)} ranges, {sum(end-start+1 for _,start,end,_ in jobs)/1024**3:.2f} GiB remaining', flush=True)

    def fetch(job):
        entry, start, end, piece = job
        length = end - start + 1
        if piece.is_file() and piece.stat().st_size == length:
            return length
        for attempt in range(5):
            try:
                have = piece.stat().st_size if piece.is_file() else 0
                assert have <= length
                session = requests.Session()
                session.trust_env = False
                url = f'https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1/resolve/{revision}/{entry["path"]}?range_request={time.time_ns()}'
                with session.get(url, headers={'Range': f'bytes={start+have}-{end}'}, stream=True, timeout=(15, 35)) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start+have}-{end}/{entry["size"]}':
                        raise ValueError('Server returned incorrect byte range')
                    with piece.open('ab' if have else 'wb') as handle:
                        for chunk in response.iter_content(1024**2):
                            handle.write(chunk)
                if piece.stat().st_size != length:
                    raise ValueError('Incorrect range size')
                return length
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(1)
    total, started = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(fetch, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), 1):
            total += future.result()
            print(f'Ranges {index}/{len(jobs)}, {total/1024**2:.0f} MiB, {total/1024**2/max(1,time.monotonic()-started):.1f} MiB/s aggregate', flush=True)
    for entry, path, part, pieces in plans:
        with part.open('ab') as output:
            for piece in pieces:
                with piece.open('rb') as handle:
                    while chunk := handle.read(4*1024**2):
                        output.write(chunk)
        assert part.stat().st_size == entry['size'] and sha(part) == entry['lfs']['oid'], 'Assembled weight checksum mismatch'
        part.replace(path)
        for piece in pieces:
            piece.resolve().relative_to(DEST)
            piece.unlink()  # Only this task's successfully assembled byte ranges.
        print('Verified '+entry['path'], flush=True)
    verified = []
    for entry in source['files']:
        path = DEST / entry['path']
        checksum = sha(path)
        assert path.stat().st_size == entry['size']
        if 'lfs' in entry:
            assert checksum == entry['lfs']['oid']
        verified.append({'path':entry['path'], 'bytes':entry['size'], 'sha256':checksum})
    source.update(status='complete_sha256_verified', verified_files=verified,
                  download_method='original sequential prefix + verified mirror concurrent ranges')
    source_path.write_text(json.dumps(source, indent=2), encoding='utf-8')
    print('COMPLETE: all SDXL base weights verified on D', flush=True)


if __name__ == '__main__':
    main()
