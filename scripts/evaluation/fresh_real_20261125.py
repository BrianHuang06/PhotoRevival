"""Frozen, source-audited real-photo comparison. Network is used only by acquire."""
import csv,json,hashlib,sys,time,secrets
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageOps
from observation_trial_20261118 import ROOT,BASE,im,read,write,sha

OUT=BASE/'real_generalization_20261125'
RAW=Path('D:/PhotoRevivalData/datasets/cma_fresh_20261125')
def rank(s):return hashlib.sha256(('generalization-20261125-'+str(s)).encode()).hexdigest()
def acquire():
    import requests
    RAW.mkdir(parents=True,exist_ok=True)
    db=list(csv.DictReader((ROOT/'MarkedImages/provenance/source_manifest.csv').open(encoding='utf-8-sig')))
    prior='\n'.join(str(r) for r in db)
    if not (RAW/'catalog.json').exists():
        data=[]
        for skip in range(0,1000,100):
            q=requests.get('https://openaccess-api.clevelandart.org/api/artworks',params=dict(department='Photography',type='Photograph',has_image=1,cc0=1,limit=100,skip=skip,created_before=1910),timeout=40)
            q.raise_for_status();data.extend(q.json()['data'])
        write(RAW/'catalog.json',data)
    items=[d for d in read(RAW/'catalog.json') if str(d['id']) not in prior and d.get('images',{}).get('web') and d.get('share_license_status')=='CC0']
    items.sort(key=lambda d:rank(d['id']))
    early=[d for d in items if any(t in d['technique'].lower() for t in ('daguerreotype','ambrotype','tintype','salted paper','calotype'))]
    chosen=(early[:36]+[d for d in items if d not in early[:36]])[:72]
    def fetch(d):
        f=RAW/(str(d['id'])+'.jpg')
        if not f.exists():
            for attempt in range(3):
                try:
                    resp=requests.get(d['images']['web']['url'],timeout=45);resp.raise_for_status()
                    from io import BytesIO
                    Image.open(BytesIO(resp.content)).verify();f.write_bytes(resp.content);break
                except requests.RequestException:
                    if attempt==2:return None
        return dict(id=str(d['id']),input=str(f),title=d['title'],date=d['creation_date'],technique=d['technique'],url=d['url'],sha256=sha(f))
    with ThreadPoolExecutor(max_workers=5) as pool:rows=list(pool.map(fetch,chosen))
    write(RAW/'sources.json',[r for r in rows if r]);print('acquired',len(items),len(early),sum(bool(r) for r in rows),flush=True)

def phash(a):
    d=cv2.dct(cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8]
    return int.from_bytes(np.packbits(d>np.median(d)).tobytes(),'big')

def screen():
    rows=read(RAW/'sources.json');known=[]
    for f in (ROOT/'MarkedImages/dataset_images').glob('*/*.png'):
        with Image.open(f) as pic:
            pic.thumbnail((160,160));a=np.array(pic.convert('L'))
        known.append(phash(a))
    assert len(known)>2000
    selected=[];rejected=[]
    for r in rows:
        with Image.open(r['input']) as pic:
            pic.thumbnail((160,160));a=np.array(pic.convert('L'))
        h=phash(a);dist=min((v^h).bit_count() for v in known)
        if dist<=8:rejected.append(dict(id=r['id'],distance=dist));continue
        known.append(h);selected.append(dict(r,min_phash_distance=dist))
    write(OUT/'screen.json',selected);write(OUT/'rejected.json',rejected)
    for start in range(0,len(selected),12):
        sheet=Image.new('RGB',(4*220,3*194),'white');d=ImageDraw.Draw(sheet)
        for j,r in enumerate(selected[start:start+12]):
            a=Image.open(r['input']).convert('RGB');a.thumbnail((218,172));x=j%4*220;y=j//4*194
            sheet.paste(a,(x,y+18));d.text((x,y),str(start+j+1)+' '+r['id'],fill='black')
        sheet.save(OUT/f'original_{start}.jpg',quality=92)
    print(len(selected),len(rejected))

if __name__=='__main__':{'acquire':acquire,'screen':screen}[sys.argv[1]]()
