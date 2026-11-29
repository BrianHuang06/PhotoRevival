"""Fetch the author's immutable ARTeFACT release into the C-drive project."""
from pathlib import Path
import concurrent.futures, hashlib, json, time, threading
import requests

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/'data/datasets/artefact'
REPO = 'danielaivanova/damaged-media'
LOCK = threading.Lock()

def say(value):
    with LOCK: print(value, flush=True)

def get_json(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.json()

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def fetch(entry, revision):
    path = DEST/entry['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = entry['lfs']['oid']
    if path.exists() and path.stat().st_size == entry['size'] and digest(path) == expected:
        say('Verified existing '+path.name)
        return dict(path=entry['path'], bytes=entry['size'], sha256=expected)
    part = path.with_suffix(path.suffix+'.part')
    for attempt in range(1, 5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset != entry['size']:
                headers = {'Range': f'bytes={offset}-'} if offset else {}
                url = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{entry["path"]}?download=true&request_time={time.time_ns()}'
                with requests.get(url, headers=headers, stream=True, timeout=(30, 90)) as response:
                    response.raise_for_status()
                    append = offset > 0 and response.status_code == 206
                    if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Wrong resume range')
                    if not append: offset = 0
                    last = time.monotonic()
                    with part.open('ab' if append else 'wb') as f:
                        for chunk in response.iter_content(4*1024**2):
                            f.write(chunk); offset += len(chunk)
                            if time.monotonic()-last > 20:
                                say(f'{path.name}: {offset/1024**2:.1f}/{entry["size"]/1024**2:.1f} MiB')
                                last = time.monotonic()
            if part.stat().st_size != entry['size'] or digest(part) != expected:
                # Discard only this downloader's incomplete, hash-failed payload.
                part.write_bytes(b'')
                raise ValueError('Download length/hash mismatch')
            part.replace(path)
            say('Downloaded and SHA256 verified '+path.name)
            return dict(path=entry['path'], bytes=entry['size'], sha256=expected)
        except (requests.RequestException, ValueError) as exc:
            say(f'{path.name}: retry {attempt}/4 ({type(exc).__name__})')
            if attempt == 4: raise
            time.sleep(2)

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    metadata = get_json(f'https://huggingface.co/api/datasets/{REPO}')
    revision = metadata['sha']
    entries = get_json(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/data')
    entries = [e for e in entries if e['path'].endswith('.parquet')]
    assert len(entries) == 28, 'Unexpected release structure'
    for name, value in [('repository.json', metadata), ('files.json', entries)]:
        (DEST/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    response = requests.get(f'https://huggingface.co/datasets/{REPO}/raw/{revision}/README.md', timeout=60)
    response.raise_for_status()
    (DEST/'AUTHOR_README.md').write_text(response.text, encoding='utf-8')
    say(f'Pinned revision {revision}; {len(entries)} files; {sum(e["size"] for e in entries)/1024**3:.2f} GiB; destination {DEST}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(lambda entry: fetch(entry, revision), entries))
    (DEST/'download_complete.json').write_text(json.dumps(dict(repository=REPO, revision=revision, files=results,
        bytes=sum(r['bytes'] for r in results), verified=True), indent=2), encoding='utf-8')
    say('COMPLETE: all 28 files SHA256 verified')

if __name__ == '__main__': main()
