"""Acquire only pinned DiffPIR source and its official general-image checkpoint."""
from __future__ import annotations
import argparse
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/diffusion_route_screen_20261007'
VENDOR = ROOT / 'third_party/diffpir_official'
WEIGHT = ROOT / 'models/base/diffpir/256x256_diffusion_uncond.pt'
URL = 'https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt'

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def fetch(url, method='GET', headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, method=method,
        headers={'User-Agent': 'PhotoRevival-reproducible-evaluation/1.0', **(headers or {})}), timeout=60)

def digest(path, name='sha256'):
    h = hashlib.new(name)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def inventory():
    import psutil
    with fetch('https://api.github.com/repos/yuanzhi-zhu/DiffPIR/commits/main') as f:
        revision = json.load(f)['sha']
    with fetch(f'https://api.github.com/repos/yuanzhi-zhu/DiffPIR/git/trees/{revision}?recursive=1') as f:
        tree = json.load(f)
    with fetch(URL, 'HEAD') as f:
        headers = dict(f.headers)
    record = dict(repository='yuanzhi-zhu/DiffPIR', revision=revision, tree=tree,
        weight_url=URL, weight_headers=headers,
        weight_bytes=int(next(v for k,v in headers.items() if k.lower()=='content-length')),
        python=sys.version, packages={k: importlib.metadata.version(k) for k in
            ('torch','diffusers','numpy','scipy','Pillow','psutil')},
        free_disk_bytes=shutil.disk_usage(ROOT).free,
        available_ram_bytes=psutil.virtual_memory().available,
        processes=[dict(pid=p.pid,cmdline=p.info['cmdline']) for p in
            psutil.process_iter(['name','cmdline']) if (p.info['name'] or '').lower().startswith('python')])
    write(OUT/'asset_inventory.json', record)
    print(json.dumps({k:v for k,v in record.items() if k not in ('tree','weight_headers','processes')}, indent=2), flush=True)
    print('processes',json.dumps(record['processes']),flush=True)

def code():
    info=json.loads((OUT/'asset_inventory.json').read_text(encoding='utf-8'))
    extra={'LICENSE','README.md','main_ddpir_inpainting.py','main_ddpir.py',
        'utils/utils_model.py','utils/utils_image.py','utils/utils_inpaint.py',
        'configs/inpaint.yaml','model_zoo/README.md','requirements.txt'}
    files={}
    for item in info['tree']['tree']:
        name=item['path']
        if item['type']!='blob' or not (name.startswith('guided_diffusion/') and name.endswith('.py') or name in extra):
            continue
        target=(VENDOR/name).resolve()
        assert target.is_relative_to(VENDOR.resolve())
        if target.exists():
            content=target.read_bytes()
        else:
            with fetch(f"https://raw.githubusercontent.com/yuanzhi-zhu/DiffPIR/{info['revision']}/{name}") as f:
                content=f.read()
        assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==item['sha'],name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): target.write_bytes(content)
        files[name]=hashlib.sha256(content).hexdigest()
    write(OUT/'vendor_manifest.json',dict(repository=info['repository'],revision=info['revision'],files=files,
        total_bytes=sum((VENDOR/n).stat().st_size for n in files)))
    print(json.dumps(dict(revision=info['revision'],files=len(files),source_bytes=sum((VENDOR/n).stat().st_size for n in files))),flush=True)

def weights():
    info=json.loads((OUT/'asset_inventory.json').read_text(encoding='utf-8'))
    size=info['weight_bytes']
    assert size<3*1024**3
    assert shutil.disk_usage(ROOT).free>size+8*1024**3
    WEIGHT.parent.mkdir(parents=True,exist_ok=True)
    downloaded=0
    if not WEIGHT.exists():
        part=WEIGHT.with_suffix('.pt.part')
        offset=part.stat().st_size if part.exists() else 0
        headers={'Range':f'bytes={offset}-{size-1}','Cache-Control':'no-cache'} if offset else {}
        with fetch(URL,headers=headers) as response:
            if offset:
                assert response.status==206
                assert response.headers['Content-Range']==f'bytes {offset}-{size-1}/{size}'
            with part.open('ab' if offset else 'wb') as f:
                report_at=time.monotonic()
                while chunk:=response.read(4*1024**2):
                    f.write(chunk); downloaded+=len(chunk)
                    if time.monotonic()-report_at>20:
                        print(json.dumps(dict(downloaded_total_bytes=f.tell(),expected_bytes=size)),flush=True)
                        report_at=time.monotonic()
        assert part.stat().st_size==size
        part.replace(WEIGHT)
    assert WEIGHT.stat().st_size==size
    expected_md5=next((v for k,v in info['weight_headers'].items() if k.lower()=='content-md5'),None)
    actual_md5=base64.b64encode(bytes.fromhex(digest(WEIGHT,'md5'))).decode()
    if expected_md5: assert actual_md5==expected_md5
    record=dict(path=str(WEIGHT.relative_to(ROOT)),bytes=size,downloaded_this_invocation=downloaded,
        sha256=digest(WEIGHT),official_url=URL,server_content_md5=expected_md5,actual_content_md5=actual_md5,
        expected_sha256_provided_by_author=False,load_policy='torch.load(weights_only=True)')
    write(OUT/'weight_manifest.json',record)
    print(json.dumps(record,indent=2),flush=True)

def probe():
    part=WEIGHT.with_suffix('.pt.part'); offset=part.stat().st_size
    for label,url,headers in [
        ('standard',URL,{'Range':f'bytes={offset}-{offset+1023}','Cache-Control':'no-cache'}),
        ('azure',URL,{'x-ms-range':f'bytes={offset}-{offset+1023}','x-ms-version':'2021-12-02'}),
        ('uncached',URL+f'?photorevival_offset={offset}',{'Range':f'bytes={offset}-{offset+1023}'})]:
        with fetch(url,headers=headers) as response:
            print(json.dumps(dict(probe=label,status=response.status,headers=dict(response.headers),
                read_1024_sha256=hashlib.sha256(response.read(1024)).hexdigest())),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['inventory','code','weights','probe'])
    globals()[p.parse_args().command]()
