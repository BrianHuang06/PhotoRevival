"""Supplemental targeted whole photographs with catalogued glass-plate cracks."""
import re
import requests
from concurrent.futures import ThreadPoolExecutor
from paired_lines_fresh import RAW as CMA,phash
from paired_lines_protocol import OUT,ROOT,read,write,sha,np,Image,ImageDraw

RESOURCES={'2016817733':('4a27187','Canal de la Viga'),'2016808483':('4a08657','San Juan Hill from Bloody Bend, Cuba'),'2016815159':('4a23443',"Soldiers Circle, Buffalo"),'2016818060':('4a27566','A Bessemer converter, McKeesport')}
IDS=list(RESOURCES)
RAW=CMA.parent/'loc_cracked_plates_20261125'


def fetch(k):
    url='https://www.loc.gov/item/'+k+'/'
    code,title=RESOURCES[k]
    # The three numeric directory levels represent 10000, 1000 and 100 buckets.
    src='https://cdn.loc.gov/service/pnp/det/'+code[:3]+'0000/'+code[:4]+'000/'+code[:5]+'00/'+code+'v.jpg'
    dest=RAW/(k+'.jpg')
    if not dest.exists():
        resp=requests.get(src,timeout=35);resp.raise_for_status()
        from io import BytesIO
        Image.open(BytesIO(resp.content)).verify();dest.write_bytes(resp.content)
    return dict(id='loc_'+k,source=k,group='fresh_crack',input=str(dest),sha256=sha(dest),url=url,download=src,title=title)


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    prior=(ROOT/'MarkedImages/provenance/source_manifest.csv').read_text(encoding='utf-8-sig')
    ids=[i for i in IDS if i not in prior]
    def safe(i):
        try:return fetch(i)
        except (ValueError,requests.RequestException,KeyError) as exc:return dict(failed=i,reason=str(exc))
    with ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(safe,ids))
    write(OUT/'loc_acquisition.json',rows)
    def sig(p):
        with Image.open(p) as im:
            im.thumbnail((160,160));return phash(np.asarray(im.convert('L')))
    known=[sig(f) for f in (ROOT/'MarkedImages/dataset_images').glob('*/*.png')]
    known.extend(sig(q['input']) for q in read(OUT/'fresh_pool.json'))
    clean=[]
    for r in rows:
        if 'failed' in r:continue
        v=sig(r['input']);diff=min((v^h).bit_count() for h in known)
        if diff>8:clean.append(dict(r,min_phash=diff));known.append(v)
    write(OUT/'loc_cases.json',clean)
    if clean:
        for start in range(0,len(clean),6):
            board=Image.new('RGB',(900,2*285),'white');draw=ImageDraw.Draw(board)
            for i,r in enumerate(clean[start:start+6]):
                a=Image.open(r['input']);a.thumbnail((298,260));x=i%3*300;y=i//3*285
                board.paste(a,(x,y+22));draw.text((x,y),r['id'],fill='black')
            board.save(OUT/f'loc_original_{start}.jpg',quality=95)
    print(len(ids),len(clean),flush=True)


if __name__=='__main__':main()
