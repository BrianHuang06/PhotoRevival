"""Download one pinned RealVisXL Inpainting release to D, verifying LFS hashes."""
from pathlib import Path
import json
import os
import time
import shutil
import requests
from concurrent.futures import ThreadPoolExecutor
import restore_sdxl_weights_20261109 as download

DEST = Path('D:/PhotoRevivalData/models/RealVisXL_V4.0_inpainting')
REPO = 'OzzyGT/RealVisXL_V4.0_inpainting'

def fetch_parallel(entry,revision):
    if not entry['path'].endswith('.safetensors'):
        return download.fetch(entry,revision)
    path=(DEST/entry['path']).resolve();path.relative_to(DEST.resolve())
    expected=entry['lfs']['oid']
    if path.exists() and path.stat().st_size==entry['size'] and download.digest(path)==expected:
        return dict(path=entry['path'],bytes=entry['size'],sha256=expected)
    prefix=path.with_name(path.name+'.download-part')
    offset=prefix.stat().st_size if prefix.exists() else 0
    assert offset<=entry['size']
    chunk_dir=path.parent/(path.name+'.ranges');chunk_dir.mkdir(exist_ok=True)
    size=32*1024**2
    ranges=[(a,min(a+size,entry['size'])-1) for a in range(offset,entry['size'],size)]
    def segment(bounds):
        start,end=bounds;target=chunk_dir/f'{start}-{end}.part'
        if target.exists() and target.stat().st_size==end-start+1:return target
        for attempt in range(30):
            try:
                cursor=start+(target.stat().st_size if target.exists() else 0)
                while cursor<=end:
                    last=min(cursor+1024**2-1,end)
                    url=f'https://huggingface.co/{REPO}/resolve/{revision}/{entry["path"]}?download=true&range_start={cursor}&nonce={time.time_ns()}'
                    with requests.get(url,headers={'Range':f'bytes={cursor}-{last}'},stream=True,timeout=(30,120)) as response:
                        response.raise_for_status()
                        assert response.status_code==206 and response.headers.get('Content-Range','').startswith(f'bytes {cursor}-{last}/'), 'Incorrect byte range'
                        with target.open('ab') as stream:
                            for chunk in response.iter_content(65536):stream.write(chunk)
                    cursor=start+target.stat().st_size
                assert target.stat().st_size==end-start+1
                return target
            except (requests.RequestException,AssertionError) as error:
                print(f'Range {start} retry {attempt+1}: {type(error).__name__}',flush=True)
                if attempt==29:raise
                time.sleep(2)
    print(f"Downloading {entry['path']} with 16 connections; reuse {offset/1024**2:.0f} MiB and existing ranges",flush=True)
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures=[executor.submit(segment,bounds) for bounds in ranges]
        last=time.monotonic()
        while not all(f.done() for f in futures):
            if time.monotonic()-last>20:
                done=sum(f.done() for f in futures)
                print(f"{entry['path']}: {done}/{len(ranges)} ranges complete",flush=True);last=time.monotonic()
            time.sleep(1)
        parts=[f.result() for f in futures]
    assembled=path.with_name(path.name+'.assembled')
    with assembled.open('wb') as out:
        if offset:
            with prefix.open('rb') as stream:shutil.copyfileobj(stream,out,4*1024**2)
        for part in parts:
            with part.open('rb') as stream:shutil.copyfileobj(stream,out,4*1024**2)
    assert assembled.stat().st_size==entry['size'] and download.digest(assembled)==expected
    assembled.replace(path)
    for scratch in [*parts,prefix]:
        scratch.resolve().relative_to(DEST.resolve())
        if scratch.exists():scratch.unlink()
    chunk_dir.rmdir()
    print('Verified '+entry['path'],flush=True)
    return dict(path=entry['path'],bytes=entry['size'],sha256=expected)

def main():
    download.REPO, download.DEST = REPO, DEST
    DEST.mkdir(parents=True, exist_ok=True)
    record = DEST / 'download_source.json'
    old = json.loads(record.read_text()) if record.exists() else None
    revision = old['revision'] if old else download.get_json(f'https://huggingface.co/api/models/{REPO}')['sha']
    entries = download.get_json(f'https://huggingface.co/api/models/{REPO}/tree/{revision}?recursive=true&limit=1000')
    selected = [e for e in entries if e['type']=='file' and (e['path'].endswith(('.json','.txt')) or e['path']=='README.md')]
    for component in ('unet','vae','text_encoder','text_encoder_2'):
        candidates = [e for e in entries if e['type']=='file' and e['path'].startswith(component+'/') and e['path'].endswith('.safetensors')]
        preferred = [e for e in candidates if '.fp16.' in e['path']]
        chosen = preferred or candidates
        assert len(chosen)==1, (component,chosen)
        selected += chosen
    metadata = dict(repo=REPO,revision=revision,destination=str(DEST),files=selected,
                    total_bytes=sum(e['size'] for e in selected),status='downloading')
    record.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f"Pinned {revision}; {metadata['total_bytes']/1024**3:.2f} GiB; all files and partial downloads on D",flush=True)
    results=[fetch_parallel(e,revision) for e in selected]
    aliases=[]
    for entry in selected:
        if entry['path'].endswith('.safetensors') and '.fp16.' not in entry['path']:
            source=DEST/entry['path']
            alias=source.with_name(source.name.replace('.safetensors','.fp16.safetensors'))
            if not alias.exists():
                os.link(source,alias)
            assert download.digest(alias)==download.digest(source)
            aliases.append(dict(source=str(source),alias=str(alias),kind='NTFS hardlink, same bytes; loader naming only'))
    metadata.update(status='complete_sha256_verified',verified_files=results,aliases=aliases)
    record.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('COMPLETE: pinned files verified, no model conversion',flush=True)

if __name__=='__main__':
    main()
