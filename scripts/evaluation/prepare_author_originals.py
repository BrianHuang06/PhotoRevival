"""Select historical originals before seeing any author-model predictions."""
from pathlib import Path
import json, hashlib
import cv2,numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/evaluations/author_eomt_originals_20261103'
B=ROOT/'artifacts/evaluations'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fps(p):
    with Image.open(p) as im:im=ImageOps.exif_transpose(im).convert('L');w,h=im.size;out=[]
    for margin in [0,.08]:
        crop=im.crop((int(w*margin),int(h*margin),int(w*(1-margin)),int(h*(1-margin))))
        for x in [crop,ImageOps.mirror(crop)]:
            v=cv2.dct(np.array(x.resize((32,32)),np.float32))[:8,:8].ravel()[1:]
            out.append(sum(int(b)<<i for i,b in enumerate(v>np.median(v))))
    return out
def main():
    OUT.mkdir(parents=True,exist_ok=True);rows=[]
    sources=[('auto_real50_20261029/protocol.json',['R02']),('scratch_examples3_own_A_20261103/selection.json',['SC01','SC02','SC03']),('new_real50_own_A_20261103/selection.json',['Q001','Q009','Q012','Q027','Q030','Q048','Q055','Q061','Q066','Q078','Q080','Q085','Q086','Q092','Q096','Q098'])]
    for source,ids in sources:
        items=read(B/source)['items']
        for rid in ids:
            r=next(x for x in items if x['review_id']==rid);p=Path(r['export_path'])
            if not p.is_absolute():p=ROOT/'MarkedImages'/p
            assert sha(p)==r['export_sha256']
            rows.append(dict(id=rid,path=str(p),sha256=sha(p),kind=r['content_type'],source_manifest=source))
    broad=read(B/'broad_mild500_20261102/records.json')
    for rid in ['N060','N038','E067','E133','P099','P226','E001','E004']:
        r=next(x for x in broad if x['id']==rid);p=Path(r['source']);assert sha(p)==r['source_sha256']
        rows.append(dict(id=rid,path=str(p),sha256=sha(p),kind=r['kind'],source_manifest='broad_mild500_20261102/records.json'))
    af=read(ROOT/'data/datasets/artefact/photo_inventory.json')['photos']
    afps=[(r,fps(ROOT/r['image'])) for r in af]
    for r in rows:
        f=fps(Path(r['path']));r['artefact_similar']=[x['review_id'] for x,fs in afps if r['sha256']==x['image_sha256'] or min((a^b).bit_count() for a in f for b in fs)<=10]
        with Image.open(r['path']) as im:r['size']=list(im.size)
    (OUT/'candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    canvas=Image.new('RGB',(240*7,280*4),'#f7f5ee');d=ImageDraw.Draw(canvas)
    for i,r in enumerate(rows):
        x=i%7*240;y=i//7*280
        with Image.open(r['path']) as im:im=ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'),(228,245));canvas.paste(im,(x+(240-im.width)//2,y+30+(245-im.height)//2))
        d.text((x+5,y+3),r['id']+(' 重合?' if r['artefact_similar'] else ''),font=font,fill='red' if r['artefact_similar'] else '#24332e')
    canvas.save(OUT/'input_contact.jpg',quality=94)
    print([(r['id'],r['artefact_similar'],r['size']) for r in rows],flush=True)
if __name__=='__main__':main()
