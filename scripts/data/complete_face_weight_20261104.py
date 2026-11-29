"""Resume verified-length official asset using disjoint HTTP byte ranges."""
from pathlib import Path
import urllib.request,concurrent.futures,time,torch,hashlib,json
DEST=Path('D:/PhotoRevivalData/models/face_loss_20261104')
NAME='recognition_arcface_ir_se50.pth';SIZE=175367323
URL='https://github.com/xinntao/facexlib/releases/download/v0.1.0/'+NAME
def main():
    prefix=DEST/'arcface.prefix';n=64*1024*1024
    with (DEST/'recognition_arcface_ir_se50.download').open('rb') as f:chunk=f.read(n)
    assert len(chunk)==n;prefix.write_bytes(chunk)
    ranges=[(a,min(SIZE-1,a+8*1024*1024-1)) for a in range(n,SIZE,8*1024*1024)]
    def fetch(pair):
        a,b=pair;path=DEST/f'arcface.{a}.part'
        for retry in range(4):
            try:
                req=urllib.request.Request(URL+'?range='+str(a)+'&t='+str(time.time_ns()),headers={'Range':f'bytes={a}-{b}','User-Agent':'PhotoRevival-research'})
                with urllib.request.urlopen(req,timeout=120) as response:
                    assert response.status==206 and response.headers.get('Content-Range')==f'bytes {a}-{b}/{SIZE}',str(response.headers)
                    content=response.read()
                assert len(content)==b-a+1;path.write_bytes(content);print('PART',a,len(content),flush=True);return path
            except Exception as e:
                print('retry',a,str(e)[:200],flush=True)
                if retry==3:raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:parts=list(pool.map(fetch,ranges))
    target=DEST/'arcface.assembled'
    with target.open('wb') as out:
        out.write(prefix.read_bytes())
        for part in parts:out.write(part.read_bytes())
    assert target.stat().st_size==SIZE
    torch.load(target,map_location='cpu',weights_only=True);target.replace(DEST/NAME)
    p=DEST/'provenance.json';record=json.loads(p.read_text())
    for row in record['files']:
        if row['file']==NAME:row.update(bytes=SIZE,sha256=hashlib.sha256((DEST/NAME).read_bytes()).hexdigest())
    p.write_text(json.dumps(record,indent=2),encoding='utf8')
    for part in [prefix,*parts]:part.unlink() # Only these explicit temporary download fragments.
    print('VERIFIED COMPLETE',flush=True)
if __name__=='__main__':main()
