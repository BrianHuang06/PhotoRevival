"""New non-test real-photo batch, provenance audit and visual input screening."""
from pathlib import Path
import sys,json,csv,random,collections,argparse
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.evaluation.more200_own import fingerprints

BASE=ROOT/'artifacts/evaluations'
OUT=BASE/'new_real50_own_A_20261103'

def prepare():
    OUT.mkdir(exist_ok=True)
    ids,hashes,paths=set(),set(),set()
    audited=[]
    def walk(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if isinstance(v,str):
                    if k=='source_id':ids.add(v)
                    if k in ('export_sha256','source_sha256'):hashes.add(v)
                    if k in ('export_path','source','source_path','input_path','image_path'):paths.add(v.replace('\\','/').lower())
                elif isinstance(v,(dict,list)):walk(v)
        elif isinstance(x,list):
            for v in x:walk(v)
    for p in BASE.rglob('*.json'):
        if OUT in p.parents or p.stat().st_size>15_000_000:continue
        if p.name not in ('protocol.json','candidates.json','selection.json','records.json','manifest.json','results.json'):continue
        try:walk(json.loads(p.read_text(encoding='utf-8-sig')));audited.append(str(p.relative_to(ROOT)))
        except (ValueError,UnicodeError):continue
    rows=list(csv.DictReader((ROOT/'MarkedImages/indexes/dataset_index.csv').open(encoding='utf-8-sig')))
    old=[];pool=[]
    for r in rows:
        path=ROOT/'MarkedImages'/r['export_path']
        used=r['source_id'] in ids or r['export_sha256'] in hashes or r['export_path'].lower() in paths or str(path).replace('\\','/').lower() in paths
        if used:old.append(r)
        elif r['split']!='test' and r['dataset_class']=='damaged_obvious' and r['content_type'] in ['single_portrait','group_portrait','architecture','outdoor_scene','indoor_scene']:
            pool.append(r)
    seen=[]
    for r in old:seen+=fingerprints(ROOT/'MarkedImages'/r['export_path'])
    random.Random(20261103).shuffle(pool)
    groups=collections.defaultdict(list)
    for r in pool:groups[(r['content_type'],r['provider'])].append(r)
    items=[];rejected=[]
    while len(items)<100:
        progress=False
        for key in sorted(groups):
            while groups[key]:
                r=groups[key].pop()
                if r['source_id'] in ids or r['export_sha256'] in hashes:continue
                fp=fingerprints(ROOT/'MarkedImages'/r['export_path'])
                if any((a^b).bit_count()<=6 for a in fp for b in seen):rejected.append(r['dataset_id']);continue
                seen+=fp;ids.add(r['source_id']);hashes.add(r['export_sha256']);r['review_id']=f'Q{len(items)+1:03d}';items.append(r);progress=True;break
            if len(items)==100:break
        if not progress:break
    (OUT/'candidates.json').write_text(json.dumps(dict(items=items,old_index_rows=len(old),eligible_pool=len(pool),audited_records=audited,perceptual_rejected=rejected,limits='Unused relative to discoverable local evaluation metadata, plus source/hash/pHash screening; not proof of no historical training exposure. Non-test only. Weak damage labels.'),ensure_ascii=False,indent=2),encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for start in range(0,len(items),25):
        canvas=Image.new('RGB',(1500,1600),'#f7f5ef');d=ImageDraw.Draw(canvas)
        for j,r in enumerate(items[start:start+25]):
            x=j%5*300;y=j//5*320
            im=ImageOps.contain(Image.open(ROOT/'MarkedImages'/r['export_path']).convert('RGB'),(290,278))
            canvas.paste(im,(x+(300-im.width)//2,y+35));d.text((x+5,y+5),r['review_id']+' '+r['provider'][:18],font=font,fill='black')
        canvas.save(OUT/f'candidates_{start+1:03d}.jpg',quality=94)
    print(json.dumps(dict(candidates=len(items),prior_index_rows=len(old),pool=len(pool),audit_files=len(audited)),ensure_ascii=False),flush=True)

if __name__=='__main__':prepare()
