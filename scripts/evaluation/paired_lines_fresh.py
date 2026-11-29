"""Obtain a separate museum-photo batch before any inference, excluding the last 72."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import csv
import requests
from fresh_real_20261125 import RAW as PREV, phash, Image, ImageDraw, np
from paired_lines_data import ROOT, OUT, read, write, sha

RAW = Path('D:/PhotoRevivalData/datasets/cma_paired_lines_20261125')


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    prior=(ROOT/'MarkedImages/provenance/source_manifest.csv').read_text(encoding='utf-8-sig')
    old=read(PREV/'sources.json')
    used={r['id'] for r in old}
    pool=[d for d in read(PREV/'catalog.json') if str(d['id']) not in used and str(d['id']) not in prior and d.get('images',{}).get('web') and d.get('share_license_status')=='CC0']
    import hashlib
    pool.sort(key=lambda r:hashlib.sha256(('line-pair-'+str(r['id'])).encode()).digest())
    fragile=[d for d in pool if any(k in d['technique'].lower() for k in ('tintype','ambrotype','daguerreotype','salted paper','calotype'))]
    seq=(fragile[:28]+[d for d in pool if d not in fragile[:28]])[:40]
    def fetch(d):
        f=RAW/(str(d['id'])+'.jpg')
        if not f.exists():
            res=requests.get(d['images']['web']['url'],timeout=45)
            res.raise_for_status()
            Image.open(BytesIO(res.content)).verify()
            f.write_bytes(res.content)
        return dict(id='cma_'+str(d['id']),source=str(d['id']),group='fresh',input=str(f),title=d['title'],url=d['url'],sha256=sha(f))
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows=list(ex.map(fetch,seq))
    known=[]
    def h(f):
        with Image.open(f) as a:
            a.thumbnail((160,160))
            return phash(np.asarray(a.convert('L')))
    for path in list((ROOT/'MarkedImages/dataset_images').glob('*/*.png'))+[r['input'] for r in old]:
        known.append(h(path))
    assert len(known)>2000
    valid=[]
    for r in rows:
        k=h(r['input'])
        dist=min((k^v).bit_count() for v in known)
        if dist>8:
            known.append(k)
            valid.append(dict(r,min_phash=dist))
    write(OUT/'fresh_pool.json',valid)
    for offset in range(0,len(valid),8):
        board=Image.new('RGB',(960,460),'white')
        pen=ImageDraw.Draw(board)
        for i,r in enumerate(valid[offset:offset+8]):
            with Image.open(r['input']) as a:
                a.thumbnail((238,209))
                x=i%4*240;y=i//4*230
                board.paste(a,(x,y+20))
                pen.text((x,y),r['id'],fill='black')
        board.save(OUT/f'fresh_original_{offset}.jpg',quality=94)
    print('eligible photos',len(valid))


if __name__=='__main__':
    main()
