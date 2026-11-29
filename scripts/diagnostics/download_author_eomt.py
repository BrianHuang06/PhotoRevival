"""Download pinned author model to the user's D-drive model store."""
from pathlib import Path
import hashlib, json, time
import requests

REPO = 'danielaivanova/artefact-eomt-dinov3'
REV = '031376d0d18550a0bcc027aeab225a48441762e1'
DEST = Path('D:/PhotoRevivalData/models/artefact-eomt-dinov3') / REV
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/author_eomt_originals_20261103'

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    DEST.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    r = session.get(f'https://huggingface.co/api/models/{REPO}/tree/{REV}', timeout=40); r.raise_for_status()
    files = [x for x in r.json() if x['path'] in ['README.md','config.json','preprocessor_config.json','model.safetensors']]
    assert len(files) == 4
    (OUT/'model_source.json').write_text(json.dumps(dict(repo=REPO,revision=REV,path=str(DEST),files=files),indent=2),encoding='utf-8')
    for item in files:
        path = DEST/item['path']; expected = item.get('lfs',{}).get('oid')
        if path.exists() and path.stat().st_size == item['size'] and (not expected or sha(path)==expected):
            print('VERIFIED existing',path.name,flush=True); continue
        partial = path.with_suffix(path.suffix+'.partial')
        for attempt in range(4):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                resp=session.get(f'https://huggingface.co/{REPO}/resolve/{REV}/{item["path"]}',headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(30,60));resp.raise_for_status()
                if offset and resp.status_code!=206: offset=0
                received=offset;last=time.monotonic()
                with partial.open('ab' if offset else 'wb') as f:
                    for chunk in resp.iter_content(4*1024*1024):
                        f.write(chunk);received+=len(chunk)
                        if time.monotonic()-last>15:
                            print(path.name,round(received/1e6),'/',round(item['size']/1e6),'MB',flush=True);last=time.monotonic()
                assert partial.stat().st_size==item['size']
                if expected: assert sha(partial)==expected
                partial.replace(path);break
            except Exception as e:
                print('retry',attempt,type(e).__name__,str(e)[:200],flush=True)
                if attempt==3: raise
        print('VERIFIED',path.name,path.stat().st_size,flush=True)
    (OUT/'download_complete.json').write_text(json.dumps(dict(repo=REPO,revision=REV,path=str(DEST),sha256={x['path']:sha(DEST/x['path']) for x in files}),indent=2),encoding='utf-8')

if __name__=='__main__': main()
