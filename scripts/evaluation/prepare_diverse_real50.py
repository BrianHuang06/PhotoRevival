"""Input-only candidate screening for the user-requested 50-photo repair review."""
from pathlib import Path
import csv,json,random,hashlib,collections
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/diverse_real50_20261029'
def main():
    assert not OUT.exists();OUT.mkdir(parents=True)
    rows=list(csv.DictReader((ROOT/'MarkedImages/indexes/damaged_index.csv').open(encoding='utf-8-sig')))
    pool=[r for r in rows if r['split']!='test' and r['provider'] in ['Library of Congress','DigitaltMuseum','Wikimedia Commons']]
    chosen=[];seen=set();rng=random.Random(20261029)
    # Labels are weak search hints only; all final choices require visual review.
    for tag in ['missing_region','tear','crack','stain','mold','scratch']:
        candidates=[r for r in pool if r['damage_'+tag]=='1' and r['source_id'] not in seen]
        rng.shuffle(candidates)
        for r in candidates[:15]:chosen.append(dict(r,screen_hint=tag));seen.add(r['source_id'])
    remainder=[r for r in pool if r['source_id'] not in seen];rng.shuffle(remainder)
    chosen+= [dict(r,screen_hint='other') for r in remainder[:max(0,100-len(chosen))]]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    for i,r in enumerate(chosen):r['candidate_id']=f'C{i+1:03d}'
    (OUT/'candidates.json').write_text(json.dumps(dict(seed=20261029,test_excluded=True,policy='Input-only provider and weak image-label stratification, final types assigned by visual review; no restoration outcomes consulted.',items=chosen),ensure_ascii=False,indent=2),encoding='utf8')
    for start in range(0,len(chosen),20):
        sheet=Image.new('RGB',(1250,1040),'#faf9f6');d=ImageDraw.Draw(sheet)
        for k,r in enumerate(chosen[start:start+20]):
            im=Image.open(ROOT/'MarkedImages'/r['export_path']).convert('RGB');im.thumbnail((242,222))
            x=(k%5)*250;y=(k//5)*260;sheet.paste(im,(x+(250-im.width)//2,y+32))
            d.text((x+4,y+2),r['candidate_id']+' '+r['dataset_id'][-6:]+' '+r['screen_hint'],font=font,fill='#222')
        sheet.save(OUT/f'candidates_{start//20+1}.jpg',quality=94)
    print('pool',len(pool),'candidates',len(chosen),'hints',dict(collections.Counter(r['screen_hint'] for r in chosen)))
if __name__=='__main__':main()
