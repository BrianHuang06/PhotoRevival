"""Inspect the user-selected clean directory and existing texture assets, read-only."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/datasets/03_Synthetic_Dataset/Train_GT_Clean'
TEXTURES=ROOT/'data/textures/Resource-Boy-Grunge-Textures/Resource Boy - Grunge Textures'
OUT=ROOT/'artifacts/dataset_audits/clean_texture_20260917'
LEGACY=ROOT/'data/work/legacy_synthetic_clean_v1'
COLOR=ROOT/'data/work/legacy_synthetic_color_excluded_20260915'

def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def readcsv(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

def write(f,v):Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def sheets(items,folder,cols,rows,size):
    folder.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(items),cols*rows):
        group=items[start:start+cols*rows];canvas=Image.new('RGB',(cols*size,rows*(size+25)),(238,238,232));d=ImageDraw.Draw(canvas)
        for i,record in enumerate(group):
            with Image.open(record['path']) as original:
                im=ImageOps.exif_transpose(original).convert('RGB');im.thumbnail((size-8,size-8))
            x,y=(i%cols)*size,(i//cols)*(size+25)
            canvas.paste(im,(x+(size-im.width)//2,y+(size-im.height)//2));d.text((x+5,y+size),record['name'],fill='black')
        canvas.save(folder/f'{start//(cols*rows)+1:02d}.jpg',quality=94)

def main():
    assert not OUT.exists(),'Inspect previous build; never overwrite audit'
    accepted={Path(r['clean_path']).name:r for r in readcsv(LEGACY/'manifest.csv')}
    rejected={r['filename']:r for r in readcsv(LEGACY/'rejected.csv')}
    color={Path(r['clean_path']).name:r for r in readcsv(COLOR/'manifest.csv')}
    assert len(accepted)==75 and len(rejected)==56 and len(color)==15
    decisions={**accepted,**rejected,**color};records=[]
    files=sorted(SOURCE.glob('*.jpg'),key=lambda f:int(f.stem.split('img')[-1]))
    assert len(files)==146 and set(f.name for f in files)==set(decisions)
    for f in files:
        row=decisions[f.name];digest=sha(f)
        assert digest==row['clean_file_sha256'],f'Historical review cannot be inherited for changed file: {f}'
        with Image.open(f) as original:
            original.verify()
        with Image.open(f) as original:im=ImageOps.exif_transpose(original).convert('RGB');im.load()
        arr=np.asarray(im);pixelhash=hashlib.sha256(f'{im.width}x{im.height}:RGB:'.encode()+arr.tobytes()).hexdigest()
        assert pixelhash==row['clean_decoded_sha256'],f.name
        reasons=[]
        if f.name in rejected:reasons=row['rejection_reasons'].split(';')
        if f.name in color:reasons=['color_photo_excluded_per_user_preference']
        if not reasons:assert min(im.size)>=256
        records.append(dict(name=f.name,path=str(f),sha256=digest,decoded_sha256=pixelhash,width=im.width,height=im.height,
            accepted=not reasons,reasons=reasons,split=row.get('split') if not reasons else None,
            flags=[x for x in row.get('quality_flags','').split(';') if x],
            review='historical visual decisions reused only after exact file and decoded-pixel hash matching; new sheets prepared for review'))
    tex=[]
    for i,f in enumerate(sorted(TEXTURES.glob('*.jpg'))):
        with Image.open(f) as original:
            size=original.size;original.verify()
        tex.append(dict(name=f.name,path=str(f),sha256=sha(f),size=list(size)))
        if (i+1)%50==0:print(f'Checked {i+1} existing textures',flush=True)
    assert len(tex)==250
    OUT.mkdir(parents=True)
    dependencies={str(f):sha(f) for f in [Path(__file__),LEGACY/'manifest.csv',LEGACY/'rejected.csv',COLOR/'manifest.csv',ROOT/'artifacts/dataset_audits/legacy_synthetic_color_20260915/selection.json']}
    write(OUT/'inspection.json',dict(source=str(SOURCE),textures=str(TEXTURES),records=records,texture_records=tex,
        counts=dict(input=len(records),accepted=sum(r['accepted'] for r in records),excluded=sum(not r['accepted'] for r in records)),
        split_counts=dict(Counter(r['split'] for r in records if r['accepted'])),dependencies=dependencies))
    sheets([r for r in records if r['accepted']],OUT/'accepted',5,5,270)
    sheets([r for r in records if not r['accepted']],OUT/'excluded',6,6,190)
    sheets(tex,OUT/'textures',10,5,190)
    print(json.dumps(dict(status='prepared',clean_sources=len(records),accepted=sum(r['accepted'] for r in records),texture_sources=len(tex),output=str(OUT))),flush=True)

if __name__=='__main__':main()
