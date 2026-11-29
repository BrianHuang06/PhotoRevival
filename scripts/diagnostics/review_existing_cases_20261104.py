"""Audit cached current-pipeline photos. No inference, training or manual masks."""
from pathlib import Path
import json, hashlib, collections
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/evaluations'
OUT = BASE / 'existing_case_review_20261104'
FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')

def rgb(p):
    with Image.open(p) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def panel(ims, labels, width=540, height=540):
    canvas = Image.new('RGB', (width * len(ims), height + 36), '#f7f6f1')
    draw = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(zip(ims, labels)):
        draw.text((i*width+8, 4), label, fill='#24342e', font=FONT)
        im = ImageOps.contain(im, (width-12, height-12))
        canvas.paste(im, (i*width+(width-im.width)//2, 36+(height-im.height)//2))
    return canvas

def main():
    OUT.mkdir(exist_ok=True)
    candidates = []
    for name in ['more150_own_A_20261102', 'more200_own_A_20261102', 'new_real50_own_A_20261103']:
        p = BASE/name
        protocol = read(p/'protocol.json')
        assert protocol['config_sha256'] == '1107f76e588c7b4422ddf27df8eeda78769b32213f14148eaa6e68f4a99db71a'
        for item in protocol['items']:
            rid = item['review_id']; f = p/rid
            if not (f/'own_A.png').exists() or not (f/'mask.png').exists():
                continue
            source = ROOT/'MarkedImages'/item['export_path']
            if not source.exists(): continue
            candidates.append(dict(id=rid, kind=item['content_type'], source=str(source),
                repair=str(f/'own_A.png'), mask=str(f/'mask.png'), telea=str(f/'telea.png'),
                source_sha256=item['source_sha256'], export_sha256=item.get('export_sha256',item['source_sha256']), group='内容分层抽样', provenance=str(p/'protocol.json'),
                weak_damage_labels=item.get('damage_label_list','')))
    diagnostic = []
    p = BASE/'single_multiscale_20261103'
    assert read(p/'evaluation_protocol.json')['baseline_config_sha256'] == '1107f76e588c7b4422ddf27df8eeda78769b32213f14148eaa6e68f4a99db71a'
    for rid in ['D005','D021','D033','D038','D070','D071','D072','D073','D074','D075']:
        f=p/'images'/rid; rec=read(f/'record.json')
        diagnostic.append(dict(id=rid,kind='历史诊断案例',source=str(f/'original.png'),
            repair=str(f/'baseline_A.png'),mask=str(f/'baseline_mask.png'),
            source_sha256=rec['source_sha256'],group='历史问题回归',provenance=str(f/'record.json')))
    seen={r['source_sha256'] for r in diagnostic}; selected=[]
    for kind in sorted({r['kind'] for r in candidates}):
        rows=sorted((r for r in candidates if r['kind']==kind),key=lambda r:r['source_sha256'])
        n=0
        for row in rows:
            if row['source_sha256'] in seen: continue
            selected.append(row); seen.add(row['source_sha256']);n+=1
            if n==10:break
        assert n==10, kind
    selected+=diagnostic
    save(OUT/'selection.json', dict(policy='50 photos: 10 per existing content category, SHA256 order, no output ranking; plus 10 explicit historical diagnostic cases. Exact source hashes deduplicated; not perceptual dedup or blind testing.',candidate_count=len(candidates),selected=selected))
    thumbs=[]; records=[]
    for row in selected:
        original=rgb(row['source']); repaired=rgb(row['repair'])
        a=np.asarray(original); b=np.asarray(repaired)
        with Image.open(row['mask']) as im: mask=np.array(im)>0
        assert a.shape==b.shape and mask.shape==a.shape[:2],row['id']
        overlay=a.copy();overlay[mask]=np.rint(.45*a[mask]+.55*np.array([245,45,30])).astype('uint8')
        changed=np.any(a!=b,axis=2)
        assert not changed[~mask].any(), row['id']
        row['verification']=dict(size=list(original.size),mask_fraction=float(mask.mean()),
            outside_mask_changed=int(changed[~mask].sum()),
            file_sha256={k:sha(Path(row[k])) for k in ['source','mask','repair']})
        if row['group']=='内容分层抽样':assert row['verification']['file_sha256']['source']==row['export_sha256'],row['id']
        # Save whole-photo triptychs, never crop away failures.
        ims=[original,Image.fromarray(overlay),repaired]
        panel(ims,['原图','自动检测（红色）','保留方案：检测器 + A'],640,640).save(OUT/(row['id']+'.jpg'),quality=93)
        thumbs.append(panel(ims,[row['id']+' 原图','自动检测','A 修复'],360,320))
        records.append(row)
    for start in range(0,len(thumbs),5):
        board=Image.new('RGB',(1080,356*5),'white')
        for j,im in enumerate(thumbs[start:start+5]):board.paste(im,(0,j*356))
        board.save(OUT/f'overview_{start//5+1:02d}.jpg',quality=93)
    save(OUT/'records.json',records)
    save(OUT/'verification.json',dict(count=len(records),unique_source_hashes=len(seen),
        outside_mask_changed_total=sum(r['verification']['outside_mask_changed'] for r in records),
        all_sizes_match=True,training=False,inference=False,manual_masks=False,default_changed=False,
        kinds=dict(collections.Counter(r['kind'] for r in records))))
    print(json.dumps(dict(count=len(records),ids=[r['id'] for r in records]),ensure_ascii=False))

if __name__=='__main__': main()
