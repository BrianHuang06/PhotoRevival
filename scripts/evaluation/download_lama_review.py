"""Fetch the documented simple-lama TorchScript release once, with provenance."""
from pathlib import Path
import urllib.request,json,hashlib,time
ROOT=Path(__file__).resolve().parents[2]
def main():
    folder=ROOT/'models/base/lama_review';folder.mkdir(exist_ok=True)
    out=folder/'big-lama.pt';part=folder/'big-lama.pt.partial'
    assert not out.exists() and not part.exists()
    url='https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
    start=time.monotonic();size=0
    with urllib.request.urlopen(url,timeout=30) as response,part.open('xb') as f:
        while chunk:=response.read(1024*1024):
            f.write(chunk);size+=len(chunk)
            assert size<=205803670
            if size%(32*1024*1024)==0:print(size,'bytes',flush=True)
    assert size==205803670
    with part.open('rb') as f:assert f.read(2)==b'PK'
    part.rename(out)
    record=dict(url=url,bytes=size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),seconds=time.monotonic()-start,
        architecture_source='https://github.com/advimman/lama',export_distributor='https://github.com/enesmsahin/simple-lama-inpainting',
        note='Third-party TorchScript export of big-LaMa; upstream release API provides no digest. Local SHA256 pins exact downloaded file, not an independently verified upstream checksum.')
    (folder/'provenance.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(json.dumps(record),flush=True)
if __name__=='__main__':main()
