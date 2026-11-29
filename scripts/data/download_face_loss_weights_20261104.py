"""Download official facexlib training-only assets to the user-selected D drive."""
from pathlib import Path
import hashlib,json,urllib.request,time,torch

DEST=Path('D:/PhotoRevivalData/models/face_loss_20261104')
FILES=['recognition_arcface_ir_se50.pth','detection_mobilenet0.25_Final.pth']

def main():
    DEST.mkdir(parents=True,exist_ok=True);records=[]
    for name in FILES:
        url='https://github.com/xinntao/facexlib/releases/download/v0.1.0/'+name
        path=DEST/name
        valid=False
        if path.exists():
            try:torch.load(path,map_location='cpu',weights_only=True);valid=True
            except (RuntimeError,EOFError):pass
        if not valid:
            temp=path.with_suffix('.download')
            for attempt in range(8):
                request=urllib.request.Request(url+'?download=1&attempt='+str(time.time_ns()),headers={'User-Agent':'PhotoRevival-research'})
                try:
                    with urllib.request.urlopen(request,timeout=120) as response,temp.open('wb') as out:
                        expected=int(response.headers.get('Content-Length','0'))
                        print(name,'expected',expected,flush=True)
                        while chunk:=response.read(1024*1024):out.write(chunk)
                    if expected and temp.stat().st_size!=expected:raise RuntimeError('Incomplete download')
                    torch.load(temp,map_location='cpu',weights_only=True)
                    temp.replace(path);break
                except Exception as exc:
                    print('RETRY',attempt,str(exc),flush=True)
                    if attempt==7:raise
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        records.append(dict(file=name,url=url,bytes=path.stat().st_size,sha256=digest))
        print(name,path.stat().st_size,digest,flush=True)
    (DEST/'provenance.json').write_text(json.dumps(dict(source='Official facexlib v0.1.0 release; installed facexlib loader URLs',files=records),indent=2),encoding='utf-8')

if __name__=='__main__':main()
