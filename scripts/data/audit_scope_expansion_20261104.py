"""Group candidate sources before training; never relabel clean_near as clean gold."""
from pathlib import Path
import sys,csv,random,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw,ImageFont
from photo_revival.lama_preserve_research import read,write,sha,OUT as PREV
from scripts.training.train_artefact_real import fingerprints
OUT=ROOT/'artifacts/evaluations/scope_expansion_20261104'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'source_split.json').exists():print('SOURCE SPLIT EXISTS');return
    with (ROOT/'MarkedImages/indexes/clean_index.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    p=read(PREV/'protocol.json');prior=read(ROOT/'artifacts/evaluations/targeted_pairs_20261103/protocol.json')
    protected=[r['path'] for r in p['comparison']]+[str(ROOT/r['image']) for r in p['validation']]+[r['path'] for r in p['normal_sources']]+[str(ROOT/r['image']) for r in prior['train']]
    held=[fingerprints({'image':x}) for x in sorted(set(protected))]
    def match(a,b):return min((x^y).bit_count() for x in a for y in b)<=10
    candidates=[];excluded=[]
    for i,r in enumerate(rows):
        path=ROOT/'MarkedImages'/r['export_path']
        if min(int(r['width']),int(r['height']))<384 or r['content_type']=='document':continue
        fp=fingerprints({'image':str(path)})
        if any(match(fp,f) for f in held):excluded.append(dict(id=r['dataset_id'],reason='near existing training/evaluation source'));continue
        candidates.append(dict(id=r['dataset_id'],path=str(path),sha256=sha(path),source_id=r['source_id'],original_split=r['split'],content_type=r['content_type'],provider=r['provider'],fingerprints=fp,labels='Background reference only. Existing damage unknown; outside injected damage is NOT clean ground truth.'))
        if (i+1)%100==0:print('SOURCE AUDIT',i+1,flush=True)
    parent=list(range(len(candidates)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,a in enumerate(candidates):
        for j,b in enumerate(candidates[:i]):
            if a['sha256']==b['sha256'] or a['source_id']==b['source_id'] or match(a['fingerprints'],b['fingerprints']):parent[find(i)]=find(j)
    groups=collections.defaultdict(list)
    for i,r in enumerate(candidates):groups[find(i)].append(r)
    pools=collections.defaultdict(list)
    for group in groups.values():
        # Do not move an existing validation/test source into train via a duplicate.
        split='test' if any(r['original_split']=='test' for r in group) else 'development' if any(r['original_split']=='validation' for r in group) else 'train'
        group.sort(key=lambda r:r['id']);chosen=group[0];chosen.update(split=split,group_members=[r['id'] for r in group]);pools[split].append(chosen)
    rng=random.Random(202611047);selected=[]
    for split,goal in [('train',300),('development',40),('test',50)]:
        buckets=collections.defaultdict(list)
        for r in pools[split]:buckets[r['content_type']].append(r)
        for v in buckets.values():rng.shuffle(v)
        choice=[]
        while len(choice)<goal and any(buckets.values()):
            for key in sorted(buckets):
                if buckets[key] and len(choice)<goal:choice.append(buckets[key].pop())
        assert len(choice)==goal,(split,len(choice),len(pools[split]))
        selected.extend(choice)
    write(OUT/'source_split.json',dict(seed=202611047,sources=selected,excluded=excluded,candidate_groups=len(groups),available_by_split={k:len(v) for k,v in pools.items()},counts=dict(collections.Counter(r['split'] for r in selected)),protected_paths=protected,grouping='SHA/source_id/pHash full-inset-mirror Hamming<=10 connected groups; one representative per group; preserve original test/validation priority',limitations=['Approximate grouping cannot prove all same-scene variants are separated.','These are partially damaged archive photos, NOT clean target annotations.','Held out from this experiment and filtered against recent training/evaluation; all earlier/pretrained exposure cannot be excluded.']))
    folder=OUT/'backgrounds';folder.mkdir(exist_ok=True);records=[]
    for i,r in enumerate(selected):
        with Image.open(r['path']) as im:a=ImageOps.exif_transpose(im).convert('RGB');w,h=a.size
        scale=min(1.,768/min(w,h));a=a.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS)
        # A single centered native-or-downscaled crop per independent source.
        w,h=a.size;left=max(0,(w-512)//2);top=max(0,(h-512)//2);a=a.crop((left,top,min(w,left+512),min(h,top+512)))
        arr=np.array(a);valid=np.ones(arr.shape[:2],np.uint8);pad=((0,512-arr.shape[0]),(0,512-arr.shape[1]));arr=np.pad(arr,(*pad,(0,0)),mode='reflect');valid=np.pad(valid,pad)
        path=folder/(r['id']+'.npz');np.savez_compressed(path,image=arr,valid=valid)
        records.append(dict(**r,crop_path=str(path),crop_sha256=sha(path),crop_geometry=dict(scale=scale,left=left,top=top)))
    write(OUT/'backgrounds.json',records)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',13)
    for start in range(0,len(records),30):
        canvas=Image.new('RGB',(1000,1320),'#f5f3ed');d=ImageDraw.Draw(canvas)
        for j,r in enumerate(records[start:start+30]):
            with np.load(r['crop_path']) as z:a=Image.fromarray(z['image'])
            x=j%5*200;y=j//5*220;canvas.paste(a.resize((196,196)),(x,y+22));d.text((x+2,y+2),f'{start+j:03d} {r["split"]} {r["id"][-6:]}',font=font,fill='black')
        canvas.save(OUT/f'sources_{start//30:02d}.jpg',quality=92)
    print('SPLIT COMPLETE',collections.Counter(r['split'] for r in records),flush=True)
if __name__=='__main__':main()
